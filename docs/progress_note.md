# Project status

Last updated 2026-12-04. See [`methods.md`](methods.md) for how things work and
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
- Greedy + rampdown: caps pilots on tapering batteries, as in Lee et al.'s ASA.
- Stochastic MPC: CostMPC with a departure model learned from the training months, so each
  planned kWh counts by the chance the EV is still there. Uses rampdown too. Nothing tuned.
- Perfect-foresight oracle and lower bound. The bound holds on every day of every run.
- PPO, with a shared per-charger policy, greedy initialization and validation-based checkpoint
  selection. Trained at λ = 1 and λ = 0.1, plus a run without the greedy initialization and a flat
  MLP ablation.

**Tooling**
- A paired experiment runner that checks every policy gets identical inputs, saves per-episode,
  per-EV and per-step outputs, and runs in parallel.
- `scripts/run_baselines.sh` for all non-RL runs, plus scripts for tables and figures.
- 14 tests, all passing.

## Main result

Test days, CAISO prices, λ = $1/kWh:

| policy | total cost ($/day) | gap to bound closed |
|---|---|---|
| greedy | 93.42 | 0% |
| LLF | 93.49 | −1% |
| SustainGym MPC | 96.59 | −53% |
| CostMPC | 96.52 | −52% |
| robust MPC | 93.99 | −9% |
| PPO | 93.42 (same as greedy) | 0% |
| greedy + rampdown | 93.01 | 7% |
| **stochastic MPC** | **91.92** | **25%** |
| oracle | 91.01 | 40% |
| lower bound | 87.43 | 100% |

The stochastic MPC is the best online policy: −$1.51 ± 0.78/day vs greedy on test (p = 0.06),
−$1.32 ± 0.58 on validation, and −$1.41 ± 0.48 over both (p = 0.005). It's also the cheapest online
policy at every other CAISO penalty, though not significantly. Rampdown alone is a small but
very consistent gain. Under TOU, the stochastic MPC doesn't beat greedy. More in `results.md`.

## Still to do

**Final report (4–6 pages).** Abstract, MDP formulation, methods (from `methods.md`), results,
limitations, contributions, and references. The references should include the software we used:
SustainGym, ACN-Data/acnportal, CVXPY, CLARABEL/MOSEK, Stable-Baselines3/sb3-contrib, PyTorch and
CAISO OASIS.

**Limitations to mention:**
- 2026 prices standing in for 2019.
- One training seed per PPO configuration, and 0.9–1.5M steps of training.
- The robust-MPC margin won at the edge of the range we tried.
- The stochastic MPC's gain on test alone is borderline (p = 0.06); it's clearer with validation
  included. It doesn't beat greedy under TOU.
- The departure model only uses estimated stay. ACN-Data in SustainGym has no driver IDs, so
  per-driver history isn't available.
- One site and only summer months.
- No demand charge.
- The oracle ignores battery taper and discrete pilots.

**If there's time:**
- Split the oracle's advantage into the value of knowing departures vs. knowing prices.
- Give PPO the departure-model survival probabilities as features, or train it as a
  correction on top of the stochastic MPC.
- Try a richer departure model (arrival hour, requested energy).
- Train more PPO seeds.
