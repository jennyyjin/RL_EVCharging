#!/usr/bin/env python
"""Build comparison tables (Markdown) from saved run directories. Does not re-simulate.

Usage:
    python scripts/make_tables.py results/<run_dir> [...]            one table per directory
    python scripts/make_tables.py --merge --title "..." dirA dirB    one table over several
        directories (e.g. baselines + robust-MPC margins + PPO on the same days)

"Served" fractions are pooled over all EVs in the run. kWh and $ are totals or per-day
means as labelled. Paired differences are policy minus greedy on the same day: mean ± standard
error over days. Rows marked "oracle" use actual departures and realised prices (not online).

"Avoidable unmet" excludes, per EV, the energy that could not be delivered even at the full 32 A
for the whole stay: max(0, requested - stay x 32 A x 0.017333 kWh/(A*period)). Much of the raw
unmet energy is of that kind, so the raw totals hide differences between policies.
"Gap closed" = (greedy total cost - policy total cost) / (greedy - relaxed perfect-foresight
bound), on the same days: 0 = greedy, 1 = the bound.
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

KWH_PER_A_PERIOD = 208 * 5 / 60 / 1000
READABLE = {'greedy_rd': 'greedy + rampdown', 'mpc_stoch': 'stochastic MPC',
            'mpc_stoch_nord': 'stochastic MPC, no rampdown'}


def label(row) -> str:
    if row.policy == 'mpc_robust':
        return f'mpc_robust ({int(row.departure_margin_min)} min)'
    if row.policy == 'oracle':
        return 'oracle (perfect foresight)'
    if row.policy in READABLE:
        return READABLE[row.policy]
    if row.policy == 'ppo' and isinstance(row.get('ppo_model'), str):
        return f"ppo [{row.ppo_model.rstrip('/').split('/')[-1]}]"
    return row.policy


def load(dirs: list[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    eps, evs = [], []
    for d in dirs:
        ep = pd.read_csv(f'{d}/episodes.csv')
        ev = pd.read_csv(f'{d}/evs.csv')
        if 'departure_margin_min' not in ep:
            ep['departure_margin_min'] = 0
        ep['label'] = ep.apply(label, axis=1)
        stay_kwh = (ev.departure - ev.arrival) * 32 * KWH_PER_A_PERIOD
        ev['avoidable_unmet_kwh'] = np.maximum(0.0, ev.unmet_kwh - np.maximum(0.0, ev.requested_kwh - stay_kwh))
        mapping = ep[['policy', 'label']].drop_duplicates()
        assert mapping.policy.is_unique, f'{d}: one policy has several labels (one margin per run dir)'
        ev = ev.merge(mapping, on='policy', validate='many_to_one')
        eps.append(ep); evs.append(ev)
    ep, ev = pd.concat(eps, ignore_index=True), pd.concat(evs, ignore_index=True)
    avoid = ev.groupby(['label', 'seed']).avoidable_unmet_kwh.sum().rename('avoidable_unmet_kwh')
    ep = ep.merge(avoid, left_on=['label', 'seed'], right_index=True, how='left')
    ep['avoidable_unmet_kwh'] = ep.avoidable_unmet_kwh.fillna(0.0)  # days without EVs
    dup = ep.duplicated(['label', 'seed'])
    assert not dup.any(), f'the same policy/day appears twice: {ep[dup][["label", "seed"]].values[:3]}'
    if 'input_hash' in ep:  # every policy must have seen identical inputs on each day
        per_seed = ep.groupby('seed').input_hash.nunique()
        assert (per_seed == 1).all(), f'runs disagree on inputs for seeds {per_seed[per_seed > 1].index.tolist()}'
    return ep, ev


def describe(ep: pd.DataFrame) -> str:
    r0 = ep.iloc[0]
    days = sorted(ep.seed.unique().tolist())
    if r0.generator == 'real':
        split = f', {r0.split} split' if 'split' in ep and r0.split != 'n/a' else ''
        return (f'replayed historical ACN-Data sessions, {r0.site}, '
                f'{ep.session_day.min()} to {ep.session_day.max()} ({len(days)} days{split})')
    return (f"synthetic sessions from SustainGym's GMM fitted to ACN-Data, {r0.site}, "
            f'{r0.period}, seeds {days[0]}-{days[-1]}')


def price_note(ep: pd.DataFrame) -> str:
    m = ep.price_model.iloc[0]
    if m == 'caiso_rtm_dam':
        return ('Price: CAISO wholesale LMP at DLAP_SCE-APND. Settlement = real-time 5-min LMP; policies see the '
                'last completed real-time price and the published day-ahead forecast. Prices come from 2026 days '
                'mapped onto the 2019 sessions with the same weekday (OASIS no longer serves 2019).')
    if m == 'sce_tou_ev4_summer':
        return 'Price: SCE TOU EV-4 summer tariff from Lee et al. (2021), **not CAISO market data**.'
    return f'Price: `{m}`.'


def served(ev: pd.DataFrame, tol: float) -> pd.Series:
    return ev.assign(ok=ev.unmet_kwh <= tol + 1e-12).groupby('label', sort=False).ok.mean()


def paired(ep: pd.DataFrame, col: str) -> dict:
    piv = ep.pivot(index='seed', columns='label', values=col)
    out = {}
    for p in piv.columns:
        d = (piv[p] - piv['greedy']).dropna()
        se = d.std(ddof=1) / np.sqrt(len(d)) if len(d) > 1 else float('nan')
        out[p] = (d.mean(), se, int((d < -1e-9).sum()), len(d))
    return out


def table_default(ep: pd.DataFrame, ev: pd.DataFrame, title: str | None) -> None:
    s01, s1 = served(ev, 0.1), served(ev, 1.0)
    print(f'## {title or "Default SustainGym env: " + describe(ep)}\n')
    print('Reward = SustainGym default (charging profit - carbon cost - violation penalty), **not electricity cost**. '
          'Rounding = SustainGym nearest-pilot rounding (violations possible).\n')
    print('| policy | days | EVs | requested kWh | delivered kWh | unmet kWh | served (tol 1 kWh) | served (tol 0.1 kWh) | '
          'delivered / no-network bound | default reward $/day | kg CO2/day | violation steps/day | sim s/day |')
    print('|' + '---|' * 13)
    for p, x in ep.groupby('label', sort=False):
        print(f'| {p} | {len(x)} | {x.n_evs.sum()} | {x.requested_kwh.sum():.1f} | {x.delivered_kwh.sum():.1f} | '
              f'{x.unmet_kwh.sum():.1f} | {s1[p]:.3f} | {s01[p]:.3f} | '
              f'{(x.delivered_kwh / x.max_deliverable_kwh_no_network).mean():.3f} | {x["return"].mean():.3f} | '
              f'{x.emissions_kg_co2.mean():.1f} | {x.n_violation_steps.mean():.1f} | {x.episode_s.mean():.2f} |')
    print()


def table_cost(ep: pd.DataFrame, ev: pd.DataFrame, title: str | None) -> None:
    s01, s1 = served(ev, 0.1), served(ev, 1.0)
    r0 = ep.iloc[0]
    print(f'## {title or "Cost env: " + describe(ep)}\n')
    if title:
        print(f'Data: {describe(ep)}.\n')
    print(f'{price_note(ep)} Unmet-energy penalty: ${r0.unmet_penalty_per_kwh:g}/kWh at departure. '
          f'Rounding: {r0.rounding}. Solver: {", ".join(sorted(ep.solver.unique()))}. Online policies see only '
          'estimated departures and the price information above.\n')
    has_lb = ('offline_lower_bound_usd' in ep and ep.offline_lower_bound_usd.notna().any()
              and (ep.rounding == 'feasible').all())
    lb_day = (ep.dropna(subset=['offline_lower_bound_usd']).groupby('seed').offline_lower_bound_usd.first()
              if has_lb else None)
    g_tot = ep[ep.label == 'greedy'].set_index('seed').total_cost_usd if 'greedy' in set(ep.label) else None
    gap_ok = has_lb and g_tot is not None
    print('| policy | days | EVs | delivered kWh | unmet kWh/day | avoidable unmet kWh/day | served (tol 1 kWh) | '
          'served (tol 0.1 kWh) | energy cost $/day | avg price paid $/kWh | unmet penalty $/day | total cost $/day | '
          + ('gap closed | ' if gap_ok else '') + 'violation steps | sim s/day |')
    print('|' + '---|' * (14 + gap_ok))
    for p, x in ep.groupby('label', sort=False):
        gap = ''
        if gap_ok:
            xs = x.set_index('seed')
            days = xs.index.intersection(g_tot.index).intersection(lb_day.index)
            denom = (g_tot[days] - lb_day[days]).sum()
            gap = f'{(g_tot[days] - xs.total_cost_usd[days]).sum() / denom:.2f} | ' if denom > 1e-9 else 'n/a | '
        print(f'| {p} | {len(x)} | {x.n_evs.sum()} | {x.delivered_kwh.sum():.1f} | {x.unmet_kwh.mean():.1f} | '
              f'{x.avoidable_unmet_kwh.mean():.1f} | {s1[p]:.3f} | {s01[p]:.3f} | {x.energy_cost_usd.mean():.2f} | '
              f'{x.energy_cost_usd.sum() / x.delivered_kwh.sum():.4f} | {x.unmet_penalty_usd.mean():.2f} | '
              f'{x.total_cost_usd.mean():.2f} | {gap}{x.n_violation_steps.sum()} | {x.episode_s.mean():.1f} |')
    print()
    if has_lb:
        print(f'Relaxed perfect-foresight lower bound on total cost (continuous rates, no battery taper, actual '
              f'departures, realised prices): **${lb_day.mean():.2f}/day**. No policy can do better on these days.\n')
        if 'offline_status' in ep and (ep.offline_status.dropna() != 'optimal').any():
            print(f'Note: {(ep.offline_status.dropna() != "optimal").sum()} offline solves were "optimal_inaccurate".\n')
    if 'ppo_checkpoint_timesteps' in ep and ep.ppo_checkpoint_timesteps.notna().any():
        x = ep.dropna(subset=['ppo_checkpoint_timesteps']).drop_duplicates('ppo_model')
        print('PPO checkpoints (selected on validation days): ' + '; '.join(
            f'`{r.ppo_model}` at {int(r.ppo_checkpoint_timesteps):,} steps' for r in x.itertuples()) + '.\n')
    if 'greedy' not in set(ep.label):
        return
    print('**Paired difference vs. greedy (same days)**: mean ± s.e. per day; "days lower" = days on which the '
          "policy's value is below greedy's.\n")
    print('| policy | Δ energy cost $/day (days lower) | Δ delivered kWh/day | Δ unmet kWh/day (days lower) | '
          'Δ total cost $/day (days lower) |')
    print('|---|---|---|---|---|')
    pc, pdlv, pu, pt = (paired(ep, c) for c in ['energy_cost_usd', 'delivered_kwh', 'unmet_kwh', 'total_cost_usd'])
    for p in ep.label.unique():
        if p == 'greedy':
            continue
        f = lambda t, lower=True: f'{t[0]:+.2f} ± {t[1]:.2f}' + (f' ({t[2]}/{t[3]})' if lower else '')  # noqa: E731
        print(f'| {p} | {f(pc[p])} | {f(pdlv[p], False)} | {f(pu[p])} | {f(pt[p])} |')
    print()
    ppo = ep[ep.policy == 'ppo']
    if ppo.label.nunique() > 1:
        per = ppo.groupby('label')[['total_cost_usd', 'energy_cost_usd', 'unmet_kwh']].mean()
        print(f'PPO across {len(per)} training seeds (mean ± sd of per-seed means): total cost '
              f'${per.total_cost_usd.mean():.2f} ± {per.total_cost_usd.std(ddof=1):.2f}/day, energy cost '
              f'${per.energy_cost_usd.mean():.2f} ± {per.energy_cost_usd.std(ddof=1):.2f}/day, unmet '
              f'{per.unmet_kwh.mean():.1f} ± {per.unmet_kwh.std(ddof=1):.1f} kWh/day.\n')
    print()
    if 'llf_steps_modified_by_env' in ep and ep.llf_steps_modified_by_env.notna().any():
        x = ep[ep.policy == 'llf']
        print(f"LLF check: in {int(x.llf_steps_charging.sum())} charging steps, the env's projection + rounding "
              f'changed the LLF allocation in {int(x.llf_steps_modified_by_env.sum())}.\n')


def emit(ep, ev, title=None) -> None:
    (table_cost if ep.env.iloc[0] == 'cost' else table_default)(ep, ev, title)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('dirs', nargs='+')
    p.add_argument('--merge', action='store_true', help='one table over all directories')
    p.add_argument('--title')
    p.add_argument('--no-header', action='store_true')
    a = p.parse_args()
    if not a.no_header:
        print('# Results tables\n')
        print('Generated by `scripts/make_tables.py` from saved runs. Sim s/day = wall-clock seconds for the '
              '288-step loop (Apple M-series laptop; parallel runs share cores, so times are indicative).\n')
    if a.merge:
        emit(*load(a.dirs), a.title)
    else:
        for d in a.dirs:
            emit(*load([d]), a.title)
