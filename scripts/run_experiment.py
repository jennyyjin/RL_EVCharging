#!/usr/bin/env python
"""Run EV-charging policies on paired episodes and save raw outputs.

Every (policy, seed) pair gets a freshly built environment. Every policy runs on the
same seeds, and the script asserts that all policies saw identical exogenous inputs:
the sessions (arrival, actual departure, estimated departure, requested energy,
station), the MOER series and the price series. Metric definitions and units are in
README.md.

Environments
  --env default  SustainGym EVChargingEnv unchanged (default reward, nearest rounding)
  --env cost     evcharge.env.CostEVChargingEnv: price-based cost reward, an unmet-energy
                 penalty, and feasible rounding (see evcharge/env.py)

Policies
  greedy    SustainGym GreedyAlgorithm (max pilot to every EV with demand)
  llf       acnportal (ACN-Sim) least-laxity-first, using estimated departures
  mpc       SustainGym MPC (profit - carbon objective, horizon --lookahead)
  mpc_cost  evcharge.policies.CostMPC (price + unmet penalty objective; --env cost only)

Examples:
    python scripts/run_experiment.py --env default --policies greedy mpc --seeds 0
    python scripts/run_experiment.py --env cost --policies greedy llf mpc_cost --seeds 0 1 2
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import shlex
import subprocess
import sys
import time
import warnings
from datetime import datetime, timezone
from importlib.metadata import version

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from evcharge import compat  # noqa: E402  (must precede sustaingym imports)

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sustaingym.algorithms.evcharging.baselines import GreedyAlgorithm, MPC  # noqa: E402
from sustaingym.envs.evcharging import (  # noqa: E402
    EVChargingEnv, GMMsTraceGenerator, RealTraceGenerator)

from evcharge.env import CostEVChargingEnv  # noqa: E402
from evcharge.policies import LLF, CostMPC  # noqa: E402
from evcharge.prices import PRICE_MODELS  # noqa: E402

E = EVChargingEnv  # unit constants live on the class
STEPS_PER_DAY = 288
KG_CO2_COST = E.CO2_COST_PER_METRIC_TON / 1000  # $ per kg CO2
TOLS_KWH = (0.1, 1.0)  # served-EV tolerances reported in evs.csv


def make_env(args, seed: int) -> EVChargingEnv:
    if args.generator == 'real':
        gen = RealTraceGenerator(args.site, args.period, sequential=True, seed=seed)
    else:
        gen = GMMsTraceGenerator(args.site, args.period, seed=seed)
    if args.env == 'default':
        return EVChargingEnv(gen, moer_forecast_steps=args.moer_forecast_steps,
                             project_action_in_env=True, verbose=0)
    return CostEVChargingEnv(gen, PRICE_MODELS[args.price](),
                             price_forecast_steps=args.price_forecast_steps,
                             unmet_penalty=args.unmet_penalty, rounding=args.rounding,
                             moer_forecast_steps=args.moer_forecast_steps)


def make_policy(name: str, env, args):
    if name == 'greedy':
        return GreedyAlgorithm(env)
    if name == 'llf':
        return LLF(env)
    if name == 'mpc':
        return MPC(env, lookahead=args.lookahead)
    if name == 'mpc_cost':
        assert isinstance(env, CostEVChargingEnv), 'mpc_cost requires --env cost'
        return CostMPC(env, lookahead=args.cost_lookahead)
    raise ValueError(name)


def input_signature(env) -> str:
    sessions = sorted(
        (int(ev.arrival), int(ev.departure), int(ev.estimated_departure),
         round(float(ev.requested_energy), 9), ev.station_id) for ev in env._evs)
    h = hashlib.sha256(repr(sessions).encode())
    h.update(np.ascontiguousarray(env.moer).tobytes())
    h.update(str(env.data_generator.day).encode())
    if isinstance(env, CostEVChargingEnv):
        h.update(np.ascontiguousarray(env.prices).tobytes())
    return h.hexdigest()[:16]


def run_episode(policy_name: str, seed: int, args) -> tuple[dict, list[dict], list[dict]]:
    env = make_env(args, seed)
    cost_env = isinstance(env, CostEVChargingEnv)
    # Real traces: sessions come from the day selected before reset. SustainGym then
    # advances the generator's day inside reset, so MOER/sim day = session day + 1.
    session_day = str(env.data_generator.day.date()) if args.generator == 'real' else 'synthetic'
    t0 = time.perf_counter()
    obs, _ = env.reset(seed=seed)
    reset_s = time.perf_counter() - t0
    sig = input_signature(env)
    policy = make_policy(policy_name, env, args)
    compat.STATS.reset()

    steps, ep_return, done = 0, 0.0, False
    terminated = truncated = False
    step_rows = []
    prev_excess = 0.0
    llf_steps = llf_modified = 0
    t0 = time.perf_counter()
    while not done:
        t = env.t
        n_active = int((obs['demands'] > 0).sum())
        action = policy.get_action(obs)
        obs, reward, terminated, truncated, info = env.step(action)
        steps += 1
        ep_return += float(reward)
        done = terminated or truncated
        excess = info['reward_breakdown']['excess_charge']
        row = {
            'policy': policy_name, 'seed': seed, 't': t, 'reward': float(reward),
            'n_active_evs': n_active,
            'total_pilot_A': float(env._simulator.pilot_signals[:, t].sum()),
            'total_charging_A': float(env._simulator.charging_rates[:, t].sum()),
            'excess_current_A': (excess - prev_excess) / E.VIOLATION_FACTOR,
            'moer_kg_per_kwh': float(env.moer[t, 0]),
        }
        if cost_env:
            row['price_usd_per_kwh'] = float(env.prices[t])
        if policy_name == 'llf' and cost_env and env.rounding == 'feasible' and policy.last_rates_A.sum() > 0:
            llf_steps += 1
            llf_modified += not np.allclose(env.last_pilots_A, policy.last_rates_A, atol=1e-6)
        step_rows.append(row)
        prev_excess = excess
    loop_s = time.perf_counter() - t0

    full = env._get_info(all=True)
    rb = full['reward_breakdown']
    ev_rows, delivered, requested, unmet = [], 0.0, 0.0, 0.0
    served = {tol: 0 for tol in TOLS_KWH}
    for ev in full['evs']:
        d, r = float(ev.energy_delivered), float(ev.requested_energy)
        u = max(0.0, r - d)
        delivered += d; requested += r; unmet += u
        for tol in TOLS_KWH:
            served[tol] += u <= tol + 1e-12
        ev_rows.append({
            'policy': policy_name, 'seed': seed, 'session_id': ev.session_id,
            'station_id': ev.station_id, 'arrival': ev.arrival, 'departure': ev.departure,
            'estimated_departure': ev.estimated_departure,
            'requested_kwh': r, 'delivered_kwh': d, 'unmet_kwh': u})
    n_evs = len(full['evs'])
    energy_from_rates = float(env._simulator.charging_rates.sum()) * E.A_PERS_TO_KWH
    max_deliverable = sum(
        min(ev.requested_energy, (ev.departure - ev.arrival) * E.ACTION_SCALE_FACTOR * E.A_PERS_TO_KWH)
        for ev in full['evs'])

    out = {
        'env': args.env, 'policy': policy_name, 'seed': seed, 'generator': args.generator,
        'site': args.site, 'period': args.period, 'session_day': session_day,
        'moer_sim_day': str(env.data_generator.day.date()) if args.generator == 'real' else 'n/a',
        'input_hash': sig, 'solver': compat.STATS.solver,
        'lookahead': {'mpc': args.lookahead, 'mpc_cost': args.cost_lookahead}.get(policy_name),
        'steps': steps, 'terminated': bool(terminated), 'truncated': bool(truncated),
        'reset_s': reset_s, 'episode_s': loop_s,
        'n_evs': n_evs, 'requested_kwh': requested, 'delivered_kwh': delivered, 'unmet_kwh': unmet,
        'energy_frac': delivered / requested if requested > 0 else float('nan'),
        'served_frac_tol0.1': served[0.1] / n_evs if n_evs else float('nan'),
        'served_frac_tol1': served[1.0] / n_evs if n_evs else float('nan'),
        'max_deliverable_kwh_no_network': float(max_deliverable),
        'return': ep_return,
        'profit_usd': rb['profit'], 'carbon_cost_usd': rb['carbon_cost'],
        'excess_charge_usd': rb['excess_charge'],
        'emissions_kg_co2': rb['carbon_cost'] / KG_CO2_COST,
        'excess_current_A_periods': rb['excess_charge'] / E.VIOLATION_FACTOR,
        'n_violation_steps': int(sum(r['excess_current_A'] > 1e-6 for r in step_rows)),
        'n_solves': compat.STATS.n_solves, 'n_non_optimal_solves': compat.STATS.n_non_optimal,
        'solver_statuses': json.dumps(compat.STATS.statuses),
        'energy_from_rates_kwh': energy_from_rates,
    }
    if cost_env:
        cb = full['cost_breakdown']
        out.update({
            'price_model': env.price_model.name, 'price_day': str(env.price_day),
            'rounding': env.rounding, 'unmet_penalty_per_kwh': env.unmet_penalty,
            'energy_cost_usd': cb['energy_cost'],
            'unmet_penalty_usd': cb['unmet_penalty'],
            'total_cost_usd': cb['energy_cost'] + cb['unmet_penalty'],
            'avg_price_paid_usd_per_kwh': cb['energy_cost'] / cb['delivered_kwh'] if cb['delivered_kwh'] > 0 else float('nan'),
            'unmet_kwh_at_departure_env': cb['unmet_kwh_at_departure'],
            'delivered_kwh_env': cb['delivered_kwh'],
            'n_reclaim_increments': env.rounding_stats['n_reclaim_increments'],
            'n_floor_infeasible_fixups': env.rounding_stats['n_floor_infeasible_fixups'],
        })
        if policy_name == 'llf':
            out['llf_steps_modified_by_env'] = llf_modified
            out['llf_steps_charging'] = llf_steps
    check_invariants(out)
    env.close()
    return out, ev_rows, step_rows


def check_invariants(row: dict) -> None:
    for k, v in row.items():
        if isinstance(v, float) and not k.startswith(('energy_frac', 'served_frac', 'avg_price')):
            assert math.isfinite(v), f'{k} is not finite: {v}'
    assert row['terminated'], 'episode did not terminate'
    assert row['steps'] == STEPS_PER_DAY, f"expected {STEPS_PER_DAY} steps, got {row['steps']}"
    tol = lambda x: 1e-6 * max(1.0, abs(x))  # noqa: E731
    assert abs(row['energy_from_rates_kwh'] - row['delivered_kwh']) <= tol(row['delivered_kwh']), \
        'delivered energy from EV records disagrees with simulator charging rates'
    assert row['delivered_kwh'] <= row['requested_kwh'] + 1e-6, 'delivered more than requested'
    assert abs(row['profit_usd'] - row['delivered_kwh'] * E.MARGINAL_PROFIT_PER_KWH) <= tol(row['profit_usd'])
    if 'energy_cost_usd' in row:
        # the env's per-departure unmet accounting must match the final EV records
        assert abs(row['unmet_kwh_at_departure_env'] - row['unmet_kwh']) <= tol(row['unmet_kwh']), \
            (row['unmet_kwh_at_departure_env'], row['unmet_kwh'])
        assert abs(row['delivered_kwh_env'] - row['delivered_kwh']) <= tol(row['delivered_kwh'])
        assert abs(row['unmet_penalty_usd'] - row['unmet_penalty_per_kwh'] * row['unmet_kwh']) <= tol(row['unmet_penalty_usd'])
        if row['rounding'] == 'feasible':
            assert row['n_violation_steps'] == 0, 'feasible rounding produced a network violation'


def env_versions() -> dict:
    pkgs = ['sustaingym', 'acnportal', 'cvxpy', 'Mosek', 'clarabel', 'numpy', 'pandas',
            'scikit-learn', 'gymnasium']
    out = {'python': sys.version.split()[0], 'platform': platform.platform()}
    for p in pkgs:
        try:
            out[p] = version(p)
        except Exception:
            out[p] = None
    try:
        here = os.path.dirname(os.path.abspath(__file__))
        out['git_commit'] = subprocess.check_output(
            ['git', 'rev-parse', '--short', 'HEAD'], cwd=here, stderr=subprocess.DEVNULL).decode().strip()
        out['git_dirty'] = bool(subprocess.check_output(['git', 'status', '--porcelain'], cwd=here).decode().strip())
    except Exception:
        out['git_commit'] = None
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--env', choices=['default', 'cost'], default='cost')
    p.add_argument('--policies', nargs='+', default=['greedy', 'llf', 'mpc_cost'],
                   choices=['greedy', 'llf', 'mpc', 'mpc_cost'])
    p.add_argument('--generator', choices=['real', 'gmm'], default='real',
                   help='real = replay bundled historical ACN-Data sessions (sequential days); '
                        'gmm = synthetic sessions sampled from SustainGym\'s bundled GMM fitted to ACN-Data')
    p.add_argument('--site', default='caltech', choices=['caltech', 'jpl'])
    p.add_argument('--period', default='Summer 2019',
                   help='"Summer 2019", "Fall 2019", "Spring 2020" or "Summer 2021"')
    p.add_argument('--seeds', nargs='+', type=int, default=[0],
                   help='real: seed s replays day (period start + s); gmm: RNG seed')
    p.add_argument('--lookahead', type=int, default=12, help='SustainGym MPC horizon, 5-min steps (<= 36)')
    p.add_argument('--cost-lookahead', type=int, default=144, help='CostMPC horizon, 5-min steps (144 = 12 h)')
    p.add_argument('--moer-forecast-steps', type=int, default=36)
    p.add_argument('--price', choices=sorted(PRICE_MODELS), default='tou')
    p.add_argument('--price-forecast-steps', type=int, default=144)
    p.add_argument('--unmet-penalty', type=float, default=1.0, help='$ per kWh unmet at departure')
    p.add_argument('--rounding', choices=['feasible', 'sustaingym'], default='feasible')
    p.add_argument('--solver', default='MOSEK', help='cvxpy solver for projection + MPC (MOSEK, CLARABEL, SCS)')
    p.add_argument('--out', default='results/scratch/run')
    args = p.parse_args()

    warnings.filterwarnings('ignore')  # SustainGym also silences warnings when verbose=0
    compat.install_solver(args.solver)
    os.makedirs(args.out, exist_ok=True)

    rows, ev_rows, step_rows = [], [], []
    for seed in args.seeds:
        for pol in args.policies:
            row, evs, steps = run_episode(pol, seed, args)
            rows.append(row); ev_rows += evs; step_rows += steps
            cost = f" cost=${row['energy_cost_usd']:.2f} $/kWh={row['avg_price_paid_usd_per_kwh']:.4f}" \
                if 'energy_cost_usd' in row else f" return={row['return']:.4f}"
            print(f"seed={seed} {pol:8s} day={row['session_day']} evs={row['n_evs']:3d} "
                  f"delivered={row['delivered_kwh']:.1f}/{row['requested_kwh']:.1f} kWh "
                  f"unmet={row['unmet_kwh']:.1f}{cost} viol_steps={row['n_violation_steps']} "
                  f"t={row['episode_s']:.1f}s", flush=True)

    df = pd.DataFrame(rows)
    per_seed = df.groupby('seed')['input_hash'].nunique()
    assert (per_seed == 1).all(), f'policies saw different inputs: {per_seed[per_seed > 1].to_dict()}'

    df.to_csv(os.path.join(args.out, 'episodes.csv'), index=False)
    pd.DataFrame(ev_rows).to_csv(os.path.join(args.out, 'evs.csv'), index=False)
    pd.DataFrame(step_rows).to_csv(os.path.join(args.out, 'steps.csv'), index=False)
    with open(os.path.join(args.out, 'run_config.json'), 'w') as f:
        json.dump({'args': vars(args), 'command': shlex.join(['python'] + sys.argv),
                   'utc_time': datetime.now(timezone.utc).isoformat(timespec='seconds'),
                   'versions': env_versions(), 'paired_inputs_identical': True}, f, indent=2)
    print(f'Saved to {args.out}/ (episodes.csv, evs.csv, steps.csv, run_config.json)')


if __name__ == '__main__':
    main()
