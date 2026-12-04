# Project status

Last updated 2026-12-03. See [`methods.md`](methods.md) for how things work and
[`results.md`](results.md) for the numbers.

## Decisions

- Unmet energy (kWh) is the main service metric. We also report avoidable unmet energy, the part a
  policy could actually have delivered.
- An EV counts as served if it ends within 1 kWh of its request. We also report a 0.1 kWh
  tolerance as a sensitivity check.
- CAISO wholesale prices are the main price setting: `DLAP_SCE-APND`, real-time settlement,
  day-ahead forecast, with negative prices kept. The SCE TOU tariff is the secondary setting.
- The main unmet penalty is λ = $1/kWh. We also sweep 0.1, 0.25 and 0.5.
- Network violations are removed by feasible rounding for every policy.
- No demand charge.

## Done

**Environment and data**
- Reproducible setup (Python 3.10.19, `sustaingym[evcharging]==0.1.7`, a lock file), with
  CLARABEL as a free fallback when MOSEK isn't licensed.
- Notes on how SustainGym's env works (`env_notes.md`), and a comparison of its MPC with Lee et
  al.'s ASA (`mpc_compatibility.md`).
- `CostEVChargingEnv`, with the cost reward, prices aligned to the session date, and feasible
  rounding.
- CAISO prices, with real-time settlement and the day-ahead forecast as published by 14:00 the day
  before. 2026 prices stand in for 2019, aligned by weekday. A test makes sure forecasts never use
  prices that weren't published yet.
- Train/validation/test splits by month: May–June, July, August 2019. All reported comparisons use
  the test days. All tuning uses validation.

**Policies**
- Greedy and SustainGym's MPC, from SustainGym.
- LLF, from acnportal (the version Lee et al. use), using only estimated departures.
- CostMPC: a 12 h price-aware MPC in the style of ASA-PM.
- Robust MPC: CostMPC planning for early departures. The 120-minute margin was picked on
  validation.
- Perfect-foresight oracle and lower bound. The bound holds on every day of every run.
- PPO, with a shared per-charger policy, greedy initialization and validation-based checkpoint
  selection. Trained at λ = 1 and λ = 0.1, plus a run without the greedy initialization and a flat
  MLP ablation.

**Tooling**
- A paired experiment runner that checks every policy gets identical inputs, saves per-episode,
  per-EV and per-step outputs, and runs in parallel.
- `scripts/run_baselines.sh` for all non-RL runs, plus scripts for tables and figures.
- 12 tests, all passing.

## Main result

Test days, CAISO prices, λ = $1/kWh:

| policy | total cost ($/day) |
|---|---|
| greedy | 93.42 |
| LLF | 93.49 |
| SustainGym MPC | 96.59 |
| CostMPC | 96.52 |
| robust MPC | 93.99 |
| PPO | 93.42 (same as greedy) |
| oracle | 91.01 |
| lower bound | 87.43 |

Nothing online beats greedy. The gap that's left is small, and closing it mostly takes knowing
when drivers will actually leave. More in `results.md`.

## Still to do

**Final report (4–6 pages).** Abstract, MDP formulation, methods (from `methods.md`), results,
limitations, contributions, and references. The references should include the software we used:
SustainGym, ACN-Data/acnportal, CVXPY, CLARABEL/MOSEK, Stable-Baselines3/sb3-contrib, PyTorch and
CAISO OASIS.

**Limitations to mention:**
- 2026 prices standing in for 2019.
- One training seed per PPO configuration, and 0.9–1.5M steps of training.
- The robust-MPC margin won at the edge of the range we tried.
- One site and only summer months.
- No demand charge.
- The oracle ignores battery taper and discrete pilots.

**If there's time:**
- Split the oracle's advantage into the value of knowing departures vs. knowing prices.
- Try larger or per-driver robust-MPC margins.
- Try PPO with per-charger rewards, actions that adjust greedy, or departure-risk features.
- Train more PPO seeds.
