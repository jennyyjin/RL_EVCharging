#!/usr/bin/env python
"""Paper figures from saved runs. Does not re-simulate.

    python scripts/make_figures.py --test results/eval/caiso_test results/eval/caiso_test_ppo_lam1_seed0 \\
        --sweep results/eval/caiso_test results/eval/caiso_test_lam* --ppo-runs results/ppo/shared_caiso_* \\
        --val results/eval/caiso_val_base results/eval/caiso_val_robust120 --out figures
    (docs/methods.md lists the exact invocation used for the paper figures)

Figures (PDF for the paper, PNG for quick viewing):
  paired_diff      per-day difference vs greedy on the test days, total cost and unmet energy
                   (95% CI over days; PPO seeds are averaged per day first, so training-seed
                   variance is reported separately in the tables)
  frontier         energy cost vs unmet energy across unmet penalties (cost-service trade-off)
  example_day      price signal and fleet charging power on one test day
  early_departure  mean unmet energy per EV by how early the driver left vs their estimate
  ppo_learning     PPO validation cost during training, with validation baselines for reference

Colour encodes the three methods under study, in fixed order: PPO (blue), CostMPC (orange) and
robust MPC (aqua). These are the first three slots of the reference palette, which also
validate for all pairs. Reference policies (greedy, LLF, oracle) are neutral grays with their own
markers and line styles, and every series is named by a direct label or a legend, so identity never
rests on colour.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

TEXT, TEXT2, GRID = '#191919', '#666666', '#e6e6e6'
STYLE = {  # label: (colour, marker, linestyle)
    'PPO': ('#257de0', 'o', '-'),
    'CostMPC': ('#f47230', 's', '-'),
    'Robust MPC': ('#00b894', 'D', '-'),
    'Stochastic MPC': ('#8e44c9', '*', '-'),
    'Greedy + rampdown': ('#4d4d4d', '>', '-.'),
    'Greedy': ('#4d4d4d', '^', '-'),
    'LLF': ('#9c9c9c', 'v', '-'),
    'SustainGym MPC': ('#b3b3b3', 'x', ':'),
    'Oracle': ('#4d4d4d', 'P', '--'),
}
ORDER = ['Greedy', 'Greedy + rampdown', 'LLF', 'SustainGym MPC', 'CostMPC', 'Robust MPC', 'PPO',
         'Stochastic MPC', 'Oracle']
NAMES = {'greedy': 'Greedy', 'llf': 'LLF', 'mpc': 'SustainGym MPC', 'mpc_cost': 'CostMPC',
         'mpc_robust': 'Robust MPC', 'ppo': 'PPO', 'oracle': 'Oracle',
         'greedy_rd': 'Greedy + rampdown', 'mpc_stoch': 'Stochastic MPC'}  # mpc_stoch_nord: tables only
KW_PER_A = 208 / 1000
LAMBDA_FREE = ('Greedy', 'Greedy + rampdown', 'LLF')  # actions do not depend on the penalty

plt.rcParams.update({
    'font.size': 8, 'axes.titlesize': 8.5, 'axes.labelsize': 8, 'xtick.labelsize': 7.5, 'ytick.labelsize': 7.5,
    'axes.edgecolor': TEXT2, 'axes.labelcolor': TEXT, 'xtick.color': TEXT2, 'ytick.color': TEXT2,
    'axes.spines.top': False, 'axes.spines.right': False, 'axes.grid': True, 'grid.color': GRID,
    'grid.linewidth': 0.6, 'axes.axisbelow': True, 'lines.linewidth': 1.4, 'legend.frameon': False,
    'savefig.dpi': 200, 'savefig.bbox': 'tight', 'pdf.fonttype': 42,
    'text.parse_math': False,  # labels contain literal '$' (dollars), never TeX
})


def load(dirs) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    eps, evs, steps = [], [], []
    for d in dirs:
        ep = pd.read_csv(f'{d}/episodes.csv')
        ep['run'] = Path(d).name
        ev = pd.read_csv(f'{d}/evs.csv'); ev['run'] = Path(d).name
        st = pd.read_csv(f'{d}/steps.csv'); st['run'] = Path(d).name
        eps.append(ep); evs.append(ev); steps.append(st)
    ep = pd.concat(eps, ignore_index=True)
    ep['name'] = ep.policy.map(NAMES)
    for col in ('departure_margin_min', 'ppo_model'):
        if col not in ep:
            ep[col] = np.nan
    # integrity: identical inputs per day across all runs; no policy/config/day appears twice
    per_seed = ep.groupby('seed').input_hash.nunique()
    assert (per_seed == 1).all(), f'runs disagree on inputs for seeds {per_seed[per_seed > 1].index.tolist()}'
    key = ['policy', 'departure_margin_min', 'ppo_model', 'unmet_penalty_per_kwh', 'seed']
    dup = ep.fillna({'departure_margin_min': -1, 'ppo_model': ''}).duplicated(key)
    assert not dup.any(), f'duplicate runs: {ep[dup][key].head(3).values.tolist()}'
    margins = ep[ep.policy == 'mpc_robust'].groupby('unmet_penalty_per_kwh').departure_margin_min.nunique()
    assert (margins <= 1).all(), 'several robust-MPC margins at one penalty; pass only the selected margin'
    return ep, pd.concat(evs, ignore_index=True), pd.concat(steps, ignore_index=True)


def per_day(ep: pd.DataFrame, cols) -> pd.DataFrame:
    """One value per (policy name, seed); PPO training seeds are averaged per day."""
    return ep.groupby(['name', 'seed'])[cols].mean().reset_index()


def save(fig, out: Path, name: str) -> None:
    for ext in ('pdf', 'png'):
        fig.savefig(out / f'{name}.{ext}')
    plt.close(fig)
    print(f'wrote {out / name}.pdf/.png')


def fig_paired(ep: pd.DataFrame, out: Path) -> None:
    assert ep.unmet_penalty_per_kwh.nunique() == 1, '--test runs must share one unmet penalty'
    lam = ep.unmet_penalty_per_kwh.iloc[0]
    d = per_day(ep, ['total_cost_usd', 'unmet_kwh'])
    names = [n for n in ORDER if n in set(d.name) and n != 'Greedy']
    fig, axes = plt.subplots(1, 2, figsize=(6.75, 0.42 * len(names) + 0.9), sharey=True)
    for ax, col, xlabel in zip(axes, ['total_cost_usd', 'unmet_kwh'],
                               [f'Δ total cost vs greedy ($/day, λ=${lam:g}/kWh)', 'Δ unmet energy vs greedy (kWh/day)']):
        piv = d.pivot(index='seed', columns='name', values=col)
        for y, n in enumerate(names):
            diff = (piv[n] - piv['Greedy']).dropna()
            m, ci = diff.mean(), 1.96 * diff.std(ddof=1) / np.sqrt(len(diff))
            c, mk, _ = STYLE[n]
            ax.errorbar(m, y, xerr=ci, fmt=mk, color=c, ms=5, capsize=2.5, elinewidth=1.2,
                        mfc=c if n != 'Oracle' else 'white', mec=c)
            ax.annotate(f'{m:+.1f}', (m, y), xytext=(0, 6), textcoords='offset points', ha='center',
                        fontsize=7, color=TEXT)
        ax.axvline(0, color=TEXT2, lw=0.8)
        ax.set_xlabel(xlabel)
        ax.grid(axis='y', visible=False)
    axes[0].set_yticks(range(len(names)), names)
    axes[0].invert_yaxis()
    n_days = d.seed.nunique()
    fig.suptitle(f'Test days (n={n_days}): mean paired difference vs greedy, 95% CI over days. Left of 0 is better.',
                 fontsize=8, color=TEXT2, x=0.01, ha='left')
    fig.tight_layout()
    save(fig, out, 'paired_diff')


def fig_frontier(ep: pd.DataFrame, out: Path) -> None:
    """Energy cost vs unmet energy, one point per (policy, penalty).

    Greedy and LLF ignore the penalty, so they are single points. SustainGym MPC has no penalty
    parameter and is left out. Identity is in a legend outside the axes. Per-point λ labels would
    overlap (the lines' ends cluster), so a note says that every line runs from λ = 1 (upper left)
    to λ = 0.1 (lower right), through 0.5 and 0.25 in order.
    """
    d = (ep[ep.policy != 'mpc'].groupby(['name', 'unmet_penalty_per_kwh'])[['energy_cost_usd', 'unmet_kwh']]
         .mean().reset_index())
    fig, ax = plt.subplots(figsize=(5.0, 2.8))
    for n in ORDER:
        x = d[d.name == n].sort_values('unmet_penalty_per_kwh')
        if x.empty:
            continue
        c, mk, ls = STYLE[n]
        same_point = len(x[['unmet_kwh', 'energy_cost_usd']].round(6).drop_duplicates()) == 1
        if same_point and x.unmet_penalty_per_kwh.nunique() > 1 and n not in LAMBDA_FREE:
            # identical behaviour at every penalty (e.g. PPO that learned greedy): one point
            lams = ', '.join(f'{v:g}' for v in x.unmet_penalty_per_kwh)
            ax.plot(x.unmet_kwh.iloc[:1], x.energy_cost_usd.iloc[:1], marker=mk, color=c, ms=6, ls='none',
                    label=f'{n} (λ={lams})')
            continue
        if x.unmet_penalty_per_kwh.nunique() > 1 and n not in LAMBDA_FREE:
            ax.plot(x.unmet_kwh, x.energy_cost_usd, ls=ls, marker=mk, color=c, ms=4.5,
                    mfc='white' if n == 'Oracle' else c, label=n)
        else:  # actions do not depend on λ (greedy, LLF), or a single run: one point
            x = x.mean(numeric_only=True).to_frame().T
            ax.plot(x.unmet_kwh, x.energy_cost_usd, marker=mk, color=c, ms=6, ls='none',
                    label=n + (' (any λ)' if n in LAMBDA_FREE else ''))
    ax.set_xlabel('Unmet energy (kWh/day)')
    ax.set_ylabel('Energy cost ($/day)')
    ax.set_title('Cost-service trade-off on test days', loc='left', color=TEXT)
    ax.text(0.98, 0.98, 'Each line: λ = 1 (upper left)\nto λ = 0.1 (lower right)', transform=ax.transAxes,
            ha='right', va='top', fontsize=6.5, color=TEXT2)
    ax.legend(fontsize=6.5, loc='upper left', bbox_to_anchor=(1.02, 1.0), borderaxespad=0)
    save(fig, out, 'frontier')


def drop_if_same_as_greedy(df: pd.DataFrame, key, value: str, fig: str) -> list[str]:
    """Policies to draw in a per-day figure. PPO is left out (with a printed note) when its values
    equal greedy's everywhere, because its line would sit exactly on top of greedy's."""
    pols = ['greedy', 'mpc_cost', 'mpc_robust', 'ppo', 'mpc_stoch']
    g = df[df.policy == 'greedy'].groupby(key)[value].mean()
    q = df[df.policy == 'ppo'].groupby(key)[value].mean()
    if not q.empty and q.index.equals(g.index) and np.allclose(q.values, g.values, atol=1e-9):
        print(f'{fig}: PPO identical to greedy on every point; drawn as greedy only (say so in the caption)')
        pols.remove('ppo')
    return pols


def fig_example_day(ep: pd.DataFrame, steps: pd.DataFrame, out: Path) -> None:
    g = ep[ep.policy == 'greedy']
    wk = g[pd.to_datetime(g.session_day).dt.weekday < 5].sort_values('n_evs')
    seed = int(wk.iloc[len(wk) // 2].seed)  # the median-busy weekday, chosen by rule, not by outcome
    day = wk[wk.seed == seed].session_day.iloc[0]
    st = steps[steps.seed == seed].copy()
    st['hour'] = st.t * 5 / 60
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(6.75, 3.6), sharex=True, gridspec_kw={'height_ratios': [1, 1.6]})
    ref = st[st.policy == 'greedy'].sort_values('t')
    a1.plot(ref.hour, ref.price_usd_per_kwh, color='#b3b3b3', lw=0.9, label='Real-time (settlement)')
    a1.step(ref.hour, ref.price_forecast_usd_per_kwh, where='post', color=TEXT, lw=1.2,
            label='Day-ahead forecast (what policies see)')
    a1.axhline(0, color=TEXT2, lw=0.6)
    a1.set_ylabel('Price ($/kWh)')
    a1.legend(loc='upper left', fontsize=7, ncol=2)
    a1.set_title(f'Example test day {day} (median-busy weekday)', loc='left', color=TEXT)
    for pol in drop_if_same_as_greedy(st, ['seed', 't'], 'total_charging_A', 'example_day'):
        x = st[st.policy == pol].groupby('t').total_charging_A.mean()  # PPO: mean over training seeds
        if x.empty:
            continue
        n = NAMES[pol]
        c, _, ls = STYLE[n]
        a2.plot(x.index * 5 / 60, x.values * KW_PER_A, color=c, ls=ls, label=n)
    a2.set_ylabel('Fleet charging power (kW)')
    a2.set_xlabel('Hour of day')
    a2.set_xlim(0, 24)
    a2.set_xticks(range(0, 25, 3))
    a2.legend(loc='upper right', fontsize=7, ncol=4)
    fig.tight_layout()
    save(fig, out, 'example_day')


def fig_early(ep_ev: pd.DataFrame, out: Path) -> None:
    ev = ep_ev.copy()
    ev['early_min'] = (ev.estimated_departure - ev.departure) * 5
    bins = [-np.inf, -60, 0, 30, 60, 120, np.inf]
    labels = ['>60\nlate', '0-60\nlate', '0-30\nearly', '30-60\nearly', '60-120\nearly', '>120\nearly']
    ev['bin'] = pd.cut(ev.early_min, bins, labels=labels, right=False)
    fig, ax = plt.subplots(figsize=(3.6, 2.7))
    for pol in drop_if_same_as_greedy(ev, ['seed', 'session_id'], 'unmet_kwh', 'early_departure'):
        x = ev[ev.policy == pol]
        if x.empty:
            continue
        m = x.groupby('bin', observed=False).unmet_kwh.mean()
        n = NAMES[pol]
        c, mk, ls = STYLE[n]
        ax.plot(range(len(labels)), m.values, color=c, marker=mk, ls=ls, ms=4, label=n)
    first_greedy_run = ev[ev.policy == 'greedy'].run.iloc[0]
    counts = ev[(ev.policy == 'greedy') & (ev.run == first_greedy_run)].groupby('bin', observed=False).size()
    ax.set_xticks(range(len(labels)), [f'{lab}\nn={counts[lab]}' for lab in labels], fontsize=6.5)
    ax.set_xlabel('Actual departure vs driver estimate (minutes)')
    ax.set_ylabel('Mean unmet energy per EV (kWh)')
    ax.set_title('Shortfall grows when drivers leave early', loc='left', color=TEXT)
    ax.legend(fontsize=7)
    save(fig, out, 'early_departure')


def fig_learning(ppo_runs, val_ep: pd.DataFrame | None, out: Path) -> None:
    """Validation total cost during training, one panel per training penalty λ.

    Greedy ignores λ, so its reference at any λ is recomputed exactly from its validation energy
    cost and unmet energy. MPC references are drawn only where a validation run exists at that λ.
    Line style separates PPO configurations (greedy-initialised or not); every seed of a
    configuration shares its style.
    """
    runs = []
    for r in ppo_runs:
        cfg = json.loads((Path(r) / 'train_config.json').read_text())['args']
        runs.append((Path(r), float(cfg['unmet_penalty']), float(cfg['greedy_init_bias']) > 0))
    lams = sorted({lam for _, lam, _ in runs}, reverse=True)
    fig, axes = plt.subplots(1, len(lams), figsize=(3.4 * len(lams), 2.8), squeeze=False)
    c = STYLE['PPO'][0]
    for ax, lam in zip(axes[0], lams):
        seen = set()
        for r, rl, init in runs:
            if rl != lam:
                continue
            v = pd.read_csv(r / 'val_curve.csv')
            lab = 'PPO, greedy-initialised' if init else 'PPO, no initial bias'
            ax.plot(v.timesteps / 1e6, v.val_total_cost_usd, color=c, ls='-' if init else '--', marker='o', ms=3,
                    label=None if lab in seen else lab)
            seen.add(lab)
        if val_ep is not None:
            refs = {}
            g = val_ep[val_ep.name == 'Greedy']
            if not g.empty:
                refs['Greedy'] = (g.energy_cost_usd + lam * g.unmet_kwh).mean()
            for n in ['CostMPC', 'Robust MPC']:
                x = val_ep[(val_ep.name == n) & np.isclose(val_ep.unmet_penalty_per_kwh, lam)]
                if not x.empty:
                    refs[n] = x.total_cost_usd.mean()
            for n, y in refs.items():  # references are often within cents of each other: legend, not labels
                ax.axhline(y, color=STYLE[n][0], ls=':', lw=1.1, label=f'{n} (validation, ${y:.2f})')
        ax.set_xlabel('Training timesteps (millions)')
        ax.set_ylabel('Validation total cost ($/day)')
        ax.set_title(f'PPO on validation days (July), λ=${lam:g}/kWh', loc='left', color=TEXT)
        ax.legend(fontsize=6.5, loc='best', handlelength=3)
    fig.tight_layout()
    save(fig, out, 'ppo_learning')


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--test', nargs='+', required=True, help='test-split run dirs at the main penalty')
    p.add_argument('--sweep', nargs='*', default=[], help='test-split run dirs at several penalties')
    p.add_argument('--ppo-runs', nargs='*', default=[], help='train_ppo.py output dirs')
    p.add_argument('--val', nargs='*', default=[], help='validation run dirs (reference lines)')
    p.add_argument('--out', default='figures')
    a = p.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    ep, ev, steps = load(a.test)
    fig_paired(ep, out)
    fig_example_day(ep, steps, out)
    fig_early(ev, out)
    if a.sweep:
        fig_frontier(load(a.sweep)[0], out)
    if a.ppo_runs:
        fig_learning(a.ppo_runs, load(a.val)[0] if a.val else None, out)


if __name__ == '__main__':
    main()
