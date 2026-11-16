# RL_EVCharging

**Reinforcement Learning for EV Charging under Market Uncertainty.** AA228/CS238 project by Jiaxin Fang
and Jenny Jin.

We schedule charging at a shared EV facility (Caltech ACN) under uncertain driver behavior and
electricity prices. The work is built on SustainGym's `EVChargingEnv`.

**Status:**
- Milestone 1 is done: SustainGym's default environment and its existing baselines run reproducibly.
- Milestone 2 is done with a **temporary time-of-use (TOU) tariff**:
  - a cost-based environment;
  - feasible rounding;
  - an LLF baseline;
  - a price-aware MPC;
  - a 30-day paired evaluation.
- Not yet done: CAISO market prices and RL.

See [`docs/progress_note.md`](docs/progress_note.md).

## Setup

Requires Python 3.10. Tested with 3.10.19 on macOS arm64.

```bash
python3.10 -m venv .venv
.venv/bin/pip install --upgrade pip
.venv/bin/pip install -r requirements.txt          # or, for exact versions: -r requirements-lock.txt
.venv/bin/python tests/test_core.py                # tariff + feasible-rounding checks
```

`requirements.txt` pins `sustaingym[evcharging]==0.1.7`. The extra is `evcharging`, not `ev`.
It also adds two dependencies SustainGym fails to declare:
- `setuptools<81`, because acnportal imports `pkg_resources`;
- `tqdm`.

### Solver / MOSEK license
SustainGym solves convex problems with MOSEK at every step, both for the env's action projection
and for MPC.
- Get a free academic license at https://www.mosek.com/products/academic-licenses/ and save it as
  `~/mosek/mosek.lic`. **Never commit the license.** `*.lic` is git-ignored. Each person needs
  their own.
- With no license, add `--solver CLARABEL`. It is free and already installed. Greedy and LLF
  results are identical; SustainGym's MPC differs slightly, because its LP has non-unique
  optima (see [`docs/mpc_compatibility.md`](docs/mpc_compatibility.md)).
- `evcharge/compat.py` routes SustainGym's solver calls through our hook. It also stubs out the
  unused `ray` import. Without a license, SustainGym's own ECOS fallback would crash.

## Reproduce

```bash
# Milestone 1: unmodified SustainGym env, greedy vs. SustainGym MPC, 7 paired days
.venv/bin/python scripts/run_experiment.py --env default --policies greedy mpc --generator real \
    --site caltech --period "Summer 2019" --seeds 0 1 2 3 4 5 6 --out results/m1_default_real_caltech_may2019_wk1
.venv/bin/python scripts/run_experiment.py --env default --policies greedy mpc --generator gmm \
    --site caltech --period "Summer 2019" --seeds 0 1 2 3 4 5 6 --out results/m1_default_gmm_caltech_summer2019

# Milestone 2: cost env (TOU tariff), 4 policies, 30 paired days (2019-05-01..30), about 10 min
.venv/bin/python scripts/run_experiment.py --env cost --price tou --policies greedy llf mpc mpc_cost \
    --generator real --site caltech --period "Summer 2019" --seeds $(seq -s ' ' 0 29) \
    --out results/m2_cost_tou_real_caltech_may2019

.venv/bin/python scripts/make_tables.py results/m1_default_real_caltech_may2019_wk1 \
    results/m1_default_gmm_caltech_summer2019 results/m2_cost_tou_real_caltech_may2019 > docs/results.md
```

Reruns produce identical metrics. Approximate wall-clock time per simulated day on an Apple M4 Pro:

| policy | s/day |
|---|---|
| greedy | 0.6 |
| LLF | 0.9 |
| SustainGym MPC | 2 |
| CostMPC, 12 h horizon | 14 |

### Environments (`--env`)
- `default`: SustainGym `EVChargingEnv`, unchanged.
  - Reward is profit − carbon cost − violation penalty.
  - Pilots are rounded to nearest *after* projection, which can exceed network limits.
- `cost`: `evcharge.env.CostEVChargingEnv`.
  - Adds `price` and `prices_ahead` (current plus the next 143 five-minute prices, $/kWh) to the
    observation.
  - Reward = −(delivered kWh × price + `--unmet-penalty` × kWh unmet at departure).
  - Energy cost and unmet penalty are logged separately.
  - **Feasible rounding**: round down to allowed pilots, then reclaim capacity while every
    network constraint holds. Applied to every policy.
  - Prices are aligned to the true session date; see [`docs/env_notes.md`](docs/env_notes.md).

### Policies (`--policies`)
- `greedy`: SustainGym `GreedyAlgorithm`. Requests the max pilot for every EV with demand. The
  env projection shares capacity.
- `llf`: acnportal (ACN-Sim) least-laxity-first, the implementation Lee et al. compare against.
  - Laxity = (estimated departure − t) − remaining A·periods ÷ max pilot.
  - Allocates the largest feasible allowed pilot to EVs in laxity order.
- `mpc`: SustainGym `MPC`. Objective is profit − carbon; horizon `--lookahead` (default 1 h).
- `mpc_cost`: `evcharge.policies.CostMPC`, our ASA-PM-style MPC.
  - Minimizes forecast energy cost + unmet penalty, with small charge-sooner and equal-sharing
    tie-breaks.
  - Horizon `--cost-lookahead` (default 12 h).
  - Uses estimated departures only.

All online policies see the same information: demands, *estimated* departures, and the tariff
or MOER forecast. None sees actual departures or future arrivals.

### Data (`--generator`)
- `real` replays historical ACN-Data sessions bundled with SustainGym. Seed *s* = day
  `period_start + s`; for example, seeds 0–29 of "Summer 2019" = 2019-05-01..30.
- `gmm` samples **synthetic** sessions from SustainGym's GMM fitted to ACN-Data.

### Prices (`--price`)
- `tou`: SCE TOU EV-4 summer tariff, as given in Lee et al. (2021) Table III.
  - Weekdays: $0.056 off-peak (23–8 h), $0.092 mid-peak (8–12, 18–23 h), $0.267 peak (12–18 h).
  - Weekends: $0.056 all day.
  - **A stopgap, not CAISO market data.** No demand charge.

## Outputs (one directory per run)
| file | contents |
|---|---|
| `episodes.csv` | one row per (policy, day) with all metrics below |
| `evs.csv` | one row per EV session: arrival / actual / estimated departure (5-min periods since midnight), requested / delivered / unmet kWh |
| `steps.csv` | one row per step: reward, active EVs, total pilot and charging current (A), excess current over limits (A), MOER, price |
| `run_config.json` | arguments, exact command, UTC time, package versions, git commit |

### Metric definitions
- **Energy**
  - `requested_kwh`: requested energy, capped at 100 kWh/EV by SustainGym.
  - `delivered_kwh`: energy delivered.
  - `unmet_kwh`: Σ max(0, requested − delivered) at departure. This is the primary service metric.
- **Served fractions**
  - `served_frac_tol1`: share of EVs with unmet ≤ 1 kWh. Primary, team decision.
  - `served_frac_tol0.1`: same with a 0.1 kWh tolerance. This one is very sensitive, because the
    battery model tapers above 80% state of charge.
- `max_deliverable_kwh_no_network`: Σ min(requested, connected duration × 32 A). An upper bound
  that ignores network limits and battery taper.
- **Cost (cost env)**
  - `energy_cost_usd`: Σ delivered kWh × price of that interval. Grid energy = delivered energy,
    since no losses are modelled.
  - `avg_price_paid_usd_per_kwh`: energy cost ÷ delivered kWh. Use this to tell genuinely cheaper
    charging from simply delivering less.
  - `unmet_penalty_usd`: penalty × unmet kWh.
  - `total_cost_usd`: energy cost + unmet penalty.
- **SustainGym default reward:** `return`, `profit_usd`, `carbon_cost_usd`, `excess_charge_usd`.
  - Not electricity cost.
  - `emissions_kg_co2` = Σ kWh × MOER.
- **Constraint violations:** `excess_current_A_periods`, `n_violation_steps`. These are
  network-limit violations the simulator applied. They must be 0 under feasible rounding, and
  the runner asserts it.
- `llf_steps_modified_by_env`: steps where the env's projection and rounding changed LLF's
  allocation.
- `n_solves`, `n_non_optimal_solves`, `solver_statuses`; `reset_s`, `episode_s` (wall-clock).

### Checks run automatically
- Identical inputs across policies on each day: a hash of the sessions (including actual and
  estimated departures), MOER and prices.
- 288 steps and termination.
- Finite values.
- Delivered energy equals the simulator's charging rates × 0.017333 kWh/(A·period).
- The env's per-departure unmet accounting equals the final EV records.
- Zero violations under feasible rounding.

## Repository layout
```
evcharge/compat.py       solver hook + ray stub (import before sustaingym)
evcharge/env.py          CostEVChargingEnv (prices, cost reward, feasible rounding)
evcharge/prices.py       price models (TOU tariff; CAISO to come)
evcharge/policies.py     LLF (acnportal wrapper), CostMPC
scripts/run_experiment.py  paired experiment runner
scripts/make_tables.py   Markdown tables from saved results
tests/test_core.py       tariff and rounding checks
docs/                    env notes, MPC compatibility note, results, progress note
results/                 curated raw outputs (results/scratch/ is git-ignored)
```
