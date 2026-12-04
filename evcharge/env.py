"""CostEVChargingEnv: SustainGym EVChargingEnv adapted to our task.

Changes relative to the parent class. Everything else (sessions, battery model,
projection QP, simulator) is inherited unchanged.

1. Electricity price (see evcharge/prices.py). The observation adds
   - 'price': the latest price known at the decision ($/kWh). For the TOU tariff this is the
     current interval's price; for CAISO it is the last completed real-time interval.
   - 'prices_ahead': the price *forecast* for the current and next K-1 intervals. For the
     tariff this equals the tariff; for CAISO it is the published day-ahead price.
   The reward always uses the *settlement* price (the tariff, or the CAISO real-time price),
   which online policies never see in advance. Prices may be negative (CAISO).
   Prices are aligned to the *session* day. For replayed real traces SustainGym
   loads MOER and starts the simulator clock one day later (see docs/env_notes.md);
   we use the true session date instead, so weekday/weekend pricing matches when
   the sessions actually happened.
2. Cost reward (reward_mode='cost'):
       r_t = -(energy_cost_t + unmet_penalty * unmet_kwh_departing_t)
   - energy_cost_t = delivered kWh in interval t * price_t. Grid energy equals
     delivered energy, since no losses are modelled.
   - The unmet-energy penalty is charged once, at the step in which an EV departs.
   - Energy cost and unmet penalty are logged separately in info['cost_breakdown'].
   - The parent's default reward components (profit, carbon, excess) are still
     computed and logged in info['reward_breakdown'].
3. Feasible rounding (rounding='feasible'). After the parent's projection, each pilot
   is rounded DOWN to an allowed pilot signal of its EVSE. Leftover capacity is then
   reclaimed greedily (largest rounding loss first), one allowed step at a time,
   while every three-phase network constraint holds. An EV may not go above the
   smallest allowed pilot that is >= its projected rate. This follows Lee et al.
   (2021) Sec. V-D, except that we drop their sum(rounded) <= sum(continuous)
   condition. The parent instead rounds to the nearest pilot, which can violate
   network limits, and the simulator then applies the violating schedule anyway.
   rounding='sustaingym' keeps the parent behaviour, for ablations.
"""
from __future__ import annotations

from typing import Any

import numpy as np
from gymnasium import spaces
from sustaingym.envs.evcharging import EVChargingEnv, RealTraceGenerator

EPS = 1e-6


class CostEVChargingEnv(EVChargingEnv):
    def __init__(self, data_generator, price_model, price_forecast_steps: int = 144,
                 unmet_penalty: float = 1.0, rounding: str = 'feasible',
                 reward_mode: str = 'cost', moer_forecast_steps: int = 36, verbose: int = 0):
        assert rounding in ('feasible', 'sustaingym') and reward_mode in ('cost', 'default')
        super().__init__(data_generator, moer_forecast_steps=moer_forecast_steps,
                         project_action_in_env=True, verbose=verbose)
        self.price_model = price_model
        self.price_forecast_steps = price_forecast_steps
        self.unmet_penalty = unmet_penalty  # $ per kWh unmet at departure
        self.rounding = rounding
        self.reward_mode = reward_mode
        self.prices: np.ndarray | None = None          # settlement, (max_timestep + 1 + K,)
        self.price_forecast: np.ndarray | None = None  # (max_timestep + 1, K)
        self.price_observed: np.ndarray | None = None  # (max_timestep + 1,)
        self.price_day = None

        self._price_now = np.zeros(1, dtype=np.float32)
        self._prices_ahead = np.zeros(price_forecast_steps, dtype=np.float32)
        self._obs['price'] = self._price_now
        self._obs['prices_ahead'] = self._prices_ahead
        self.observation_space = spaces.Dict({
            **self.observation_space.spaces,
            'price': spaces.Box(-np.inf, np.inf, shape=(1,), dtype=np.float32),
            'prices_ahead': spaces.Box(-np.inf, np.inf, shape=(price_forecast_steps,), dtype=np.float32),
        })
        self._cost_breakdown: dict[str, float] = {}
        self._setup_network_arrays()
        self.rounding_stats = {'n_floor_infeasible_fixups': 0, 'n_reclaim_increments': 0}

    # ---------- network helpers ----------
    def _setup_network_arrays(self) -> None:
        cn = self.cn
        phase = np.exp(1j * np.deg2rad(cn._phase_angles))
        self.A_tilde = cn.constraint_matrix * phase[None, :]  # [n_constraints, n_stations]
        self.limits = np.asarray(cn.magnitudes, dtype=float)
        self.allowed = [np.array(sorted(cn._EVSEs[s].allowable_pilot_signals), dtype=float)
                        for s in cn.station_ids]

    def feasible(self, pilots_A: np.ndarray) -> bool:
        return bool(np.all(np.abs(self.A_tilde @ pilots_A) <= self.limits + 1e-9))

    def _round_feasible(self, target_A: np.ndarray) -> np.ndarray:
        n = len(target_A)
        r = np.array([self.allowed[i][self.allowed[i] <= target_A[i] + EPS].max() for i in range(n)])
        cap = np.array([self.allowed[i][self.allowed[i] >= target_A[i] - EPS].min()
                        if target_A[i] <= self.allowed[i][-1] + EPS else self.allowed[i][-1]
                        for i in range(n)])
        # Rounding down should keep a feasible projection feasible. Guard anyway: with
        # phase angles, lowering one current is not guaranteed to lower every magnitude.
        while not self.feasible(r):
            i = int(np.argmax(r))
            r[i] = self.allowed[i][self.allowed[i] < r[i] - EPS].max()
            self.rounding_stats['n_floor_infeasible_fixups'] += 1
        agg = self.A_tilde @ r
        order = np.argsort(-(target_A - r), kind='stable')
        changed = True
        while changed:
            changed = False
            for i in order:
                if r[i] >= cap[i] - EPS:
                    continue
                nxt = self.allowed[i][self.allowed[i] > r[i] + EPS].min()
                new_agg = agg + self.A_tilde[:, i] * (nxt - r[i])
                if np.all(np.abs(new_agg) <= self.limits + 1e-9):
                    r[i], agg, changed = nxt, new_agg, True
                    self.rounding_stats['n_reclaim_increments'] += 1
        return r

    def _to_schedule(self, action: np.ndarray) -> dict[str, list[float]]:
        if self.rounding == 'sustaingym':
            return super()._to_schedule(action)
        a = np.clip(self._project_action(np.asarray(action, dtype=float)), 0, 1)
        pilots = self._round_feasible(a * self.ACTION_SCALE_FACTOR)
        self.last_projected_A = a * self.ACTION_SCALE_FACTOR
        self.last_pilots_A = pilots
        return {sid: [float(pilots[i])] for i, sid in enumerate(self.cn.station_ids)}

    # ---------- prices / observation ----------
    def reset(self, *, seed: int | None = None, options: dict[str, Any] | None = None):
        gen = self.data_generator
        sequential_real = isinstance(gen, RealTraceGenerator) and gen.sequential
        if sequential_real:
            gen.set_seed(seed)  # same call the parent makes; selects the session day
            session_day = gen.day.date()
        self.prices = self.price_forecast = self.price_observed = None
        super().reset(seed=seed, options=options)
        if not sequential_real:
            session_day = gen.day.date()  # GMM: synthetic sessions; use the sampled MOER day
        self.session_day = session_day
        ep = self.price_model.episode(session_day, self.max_timestep + 1, self.price_forecast_steps)
        self.price_day = ep.price_day
        self.prices, self.price_forecast, self.price_observed = ep.settlement, ep.forecast, ep.observed
        self._setup_network_arrays()
        self._departed: set[int] = set()
        self.rounding_stats = {'n_floor_infeasible_fixups': 0, 'n_reclaim_increments': 0}
        self._cost_breakdown = {'energy_cost': 0.0, 'unmet_penalty': 0.0,
                                'unmet_kwh_at_departure': 0.0, 'delivered_kwh': 0.0}
        return self._get_observation(), self._get_info()

    def _get_observation(self) -> dict[str, np.ndarray]:
        obs = super()._get_observation()
        if self.prices is not None:
            self._price_now[0] = self.price_observed[self.t]
            self._prices_ahead[:] = self.price_forecast[self.t]
        return obs

    # ---------- reward ----------
    def _get_reward(self, schedule) -> float:
        default_reward = super()._get_reward(schedule)  # keeps parent breakdown logging
        k = self.t - 1  # interval just simulated
        kwh = float(self._simulator.charging_rates[:, k].sum()) * self.A_PERS_TO_KWH
        cost = kwh * float(self.prices[k])
        unmet = 0.0
        for j, ev in enumerate(self._evs):
            if j not in self._departed and ev.departure <= self.t:
                self._departed.add(j)
                unmet += max(0.0, ev.requested_energy - ev.energy_delivered)
        penalty = self.unmet_penalty * unmet
        cb = self._cost_breakdown
        cb['energy_cost'] += cost
        cb['unmet_penalty'] += penalty
        cb['unmet_kwh_at_departure'] += unmet
        cb['delivered_kwh'] += kwh
        return -(cost + penalty) if self.reward_mode == 'cost' else default_reward

    def _get_info(self, all: bool = False) -> dict[str, Any]:
        info = super()._get_info(all)
        info['cost_breakdown'] = self._cost_breakdown
        return info
