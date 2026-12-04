"""Policies beyond SustainGym's built-ins.

LLF
    Wraps acnportal's ACN-Sim least-laxity-first, the implementation Lee et al. (2021)
    compare against. Laxity is (estimated_departure - t) - remaining_amp_periods / max_pilot,
    measured in 5-min periods; it uses only the *estimated* departure. EVs are sorted by
    increasing laxity, so negative laxity (an EV that can no longer finish on time, or one
    that has outstayed its estimate) gets the highest priority. Ties keep acnportal's
    active-session order (Python's stable sort). Each EV in turn receives the largest
    allowed pilot that is <= min(max pilot, remaining demand in A*periods) and keeps every
    three-phase constraint satisfied, given the EVs already allocated. Priorities are
    recomputed every step.

CostMPC
    A receding-horizon scheduler for our objective, structured like Lee et al.'s ASA-PM
    (Eq. 4-5). At each step it solves
        min_r  sum_tau price[t+tau] * E[tau]                       (energy cost, $)
             + unmet_penalty * sum_i (demand_i - sum_tau e_i,tau)  (projected unmet, $)
             - eps_qc * sum_tau ((L - tau) / L) * E[tau]           (charge-sooner tie-break)
             + eps_es * sum_i,tau e_i,tau^2                        (equal-sharing tie-break)
    where e_i,tau is kWh to EV i in interval t+tau and E[tau] = sum_i e_i,tau, and price[] is
    the observed price *forecast* (prices_ahead; may be negative). The constraints are:
        0 <= r <= 32 A; r = 0 after the planned departure, which is the *estimated* departure
        minus `departure_margin` steps (an EV whose planned departure has already passed is
        assumed to stay 1 step, as in SustainGym's MPC);
        sum_tau e_i,tau <= remaining demand_i; the three-phase SOC constraints at every tau.
    It applies the first step only. It sees only the current demands, estimated departures
    and the published tariff, which is the same information LLF and greedy get.
    Not modelled: the minimum-pilot constraint r_i(0) >= min pilot (handled by the env's
    feasible rounding), battery tail rampdown, and the demand charge.

    Robust variant (departure_margin > 0, policy name 'mpc_robust'). 17% of drivers leave more
    than 15 min before their estimate, and CostMPC loses energy on exactly those EVs because it
    defers charging to cheaper intervals it will not get. Planning against an earlier deadline
    hedges that risk at some energy-cost price. The margin is a single hyperparameter, chosen
    on validation days (scripts/run_experiment.py --departure-margin-min).
"""
from __future__ import annotations

from typing import Any

import cvxpy as cp
import numpy as np
from acnportal.algorithms import SortedSchedulingAlgo, least_laxity_first
import sustaingym.envs.utils as sg_utils
from sustaingym.envs.evcharging.env import magnitude_constraint


class LLF:
    def __init__(self, env):
        self.env = env
        self.algo = SortedSchedulingAlgo(sort_fn=least_laxity_first)
        self._iface = None

    def get_action(self, observation: dict[str, Any]) -> np.ndarray:
        env = self.env
        if self._iface is not env._interface:  # env.reset() builds a new interface
            self.algo.register_interface(env._interface)
            self._iface = env._interface
        sched = self.algo.run()  # dict station_id -> [pilot A]
        rates = np.zeros(env.num_stations)
        for sid, r in sched.items():
            rates[env._evse_name_to_idx[sid]] = r[0]
        self.last_rates_A = rates
        return rates / env.ACTION_SCALE_FACTOR


class CostMPC:
    def __init__(self, env, lookahead: int = 144, eps_qc: float = 1e-4, eps_es: float = 1e-4,
                 departure_margin: int = 0):
        assert lookahead <= env.price_forecast_steps
        assert departure_margin >= 0
        self.env, self.L, self.margin = env, lookahead, int(departure_margin)
        n, L = env.num_stations, lookahead
        kwh_per_unit = env.ACTION_SCALE_FACTOR * env.A_PERS_TO_KWH  # kWh per normalized unit per step
        self.traj = cp.Variable((n, L), nonneg=True)
        self.demands = cp.Parameter(n, nonneg=True)
        self.prices = cp.Parameter(L)  # signed: market prices can be negative
        self.mask = cp.Parameter((n, L), nonneg=True)
        e = self.traj * kwh_per_unit
        E = cp.sum(e, axis=0)
        w = (L - np.arange(L)) / L
        objective = cp.Minimize(
            self.prices @ E
            + env.unmet_penalty * (cp.sum(self.demands) - cp.sum(e))
            - eps_qc * (w @ E)
            + eps_es * cp.sum_squares(e))
        constraints = [
            self.traj <= self.mask,
            cp.sum(e, axis=1) <= self.demands,
            magnitude_constraint(action=self.traj, cn=env.cn),
        ]
        self.prob = cp.Problem(objective, constraints)
        assert self.prob.is_dcp() and self.prob.is_dpp()

    def get_action(self, observation: dict[str, Any]) -> np.ndarray:
        d = observation['demands']
        self.demands.value = d.astype(float)
        self.prices.value = observation['prices_ahead'][:self.L].astype(float)
        est = np.maximum(1, observation['est_departures'] - self.margin).astype(int)
        est = np.where(d > 0, est, 0)
        mask = np.zeros((self.env.num_stations, self.L))
        for i in range(self.env.num_stations):
            mask[i, :est[i]] = 1.0
        self.mask.value = mask
        sg_utils.solve_mosek(self.prob)  # routed through evcharge.compat's solver hook
        return np.clip(self.traj.value[:, 0], 0, 1)
