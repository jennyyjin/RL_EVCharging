"""Perfect-foresight offline schedule. A reference point, NOT an online policy.

solve_offline(env) must be called right after env.reset(). It solves one convex problem over
the whole day:

    min_{r,p}  sum_k price[k] * E[k]  +  unmet_penalty * sum_i (requested_i - delivered_i)
    s.t.    r[i, k] >= 0, and r[i, k] = 0 unless EV i is plugged in (k in [arrival_i, departure_i))
            sum_{i at station s} r[i, k] <= p[s, k] <= 32 A      (current <= pilot)
            three-phase network constraints on the pilots p at every k
            delivered_i = sum_k r[i, k] * kWh-per-(A*period) <= requested_i

  - price[k] is the *settlement* price (CAISO real-time, or the tariff),
  - departure_i is the *actual* departure, and
  - E[k] is the total kWh delivered in interval k.

So the oracle knows exactly what online policies must guess.

It also relaxes the simulator in two ways:
  1. rates are continuous (no discrete pilot set, no minimum pilot);
  2. there is no battery taper above 80% state of charge.

As in the simulator, network limits apply to the pilots, and each current is at most its
pilot. Any trajectory the simulator can produce under feasible rounding (allowed pilots that
satisfy the network constraints, and currents at or below pilots because of battery taper or
completion) is therefore feasible here. So the optimal value `lower_bound_usd` is a valid lower
bound on the total cost (energy cost + unmet penalty) of ANY policy, online or not, on that
day. It is valid for runs with rounding='feasible'. SustainGym's own rounding can violate
network limits, so it is not covered.

OraclePolicy plays this schedule through the real environment (projection, feasible rounding,
battery taper). Its realised cost is therefore achievable, and at least the bound.
"""
from __future__ import annotations

from dataclasses import dataclass

import cvxpy as cp
import numpy as np
from sustaingym.envs.evcharging.env import magnitude_constraint

from evcharge import compat


@dataclass
class OfflineSolution:
    lower_bound_usd: float        # optimal value of the relaxed perfect-foresight problem
    energy_cost_usd: float
    unmet_kwh: float
    station_rates_A: np.ndarray   # (num_stations, T) planned pilot per station and interval
    status: str


def solve_offline(env, unmet_penalty: float | None = None) -> OfflineSolution:
    lam = env.unmet_penalty if unmet_penalty is None else unmet_penalty
    T, n_st = env.max_timestep, env.num_stations
    kwh = env.A_PERS_TO_KWH
    imax = float(env.ACTION_SCALE_FACTOR)  # 32 A EVSE limit; EV battery max power (100 kW) never binds
    evs = list(env._evs)
    if not evs:
        return OfflineSolution(0.0, 0.0, 0.0, np.zeros((n_st, T)), cp.OPTIMAL)

    n = len(evs)
    mask = np.zeros((n, T))
    S = np.zeros((n_st, n))  # station <- EV aggregation
    for i, ev in enumerate(evs):
        mask[i, int(ev.arrival):min(int(ev.departure), T)] = 1.0
        S[env._evse_name_to_idx[ev.station_id], i] = 1.0
    req = np.array([float(ev.requested_energy) for ev in evs])
    price = np.asarray(env.prices[:T], dtype=float)

    X = cp.Variable((n, T), nonneg=True)     # EV charging currents, A
    P = cp.Variable((n_st, T), nonneg=True)  # station pilots, A
    delivered = kwh * cp.sum(X, axis=1)
    energy = kwh * cp.sum(X, axis=0)
    cons = [X <= imax * mask, S @ X <= P, P <= imax, delivered <= req,
            magnitude_constraint(action=P / imax, cn=env.cn)]
    obj = price @ energy + lam * cp.sum(req - delivered)
    prob = cp.Problem(cp.Minimize(obj), cons)
    prob.solve(solver=compat.STATS.solver)
    if prob.status not in (cp.OPTIMAL, cp.OPTIMAL_INACCURATE):
        raise RuntimeError(f'offline problem status {prob.status}')
    # OPTIMAL_INACCURATE is kept but recorded (episodes.csv offline_status); tables flag it
    x = np.clip(X.value, 0, imax) * mask
    e_cost = float(price @ (kwh * x.sum(axis=0)))
    unmet = float(np.maximum(req - kwh * x.sum(axis=1), 0).sum())
    return OfflineSolution(float(prob.value), e_cost, unmet, S @ x, prob.status)


class OraclePolicy:
    """Plays the perfect-foresight schedule. Uses actual departures and realised prices."""
    uses_future_information = True

    def __init__(self, env):
        self.env = env
        self.solution: OfflineSolution | None = None

    def get_action(self, observation) -> np.ndarray:
        env = self.env
        if env.t == 0 or self.solution is None:
            self.solution = solve_offline(env)
        t = min(env.t, env.max_timestep - 1)
        return np.clip(self.solution.station_rates_A[:, t] / env.ACTION_SCALE_FACTOR, 0, 1)
