# RL_EVCharging

**Reinforcement Learning for EV Charging under Market Uncertainty.** AA228/CS238 project by Jiaxin Fang
and Jenny Jin.

We schedule charging at a shared EV facility (the Caltech ACN) when driver departures and
electricity prices are uncertain, and compare reinforcement learning against rule-based and
optimization-based schedulers. Everything is built on SustainGym's `EVChargingEnv`.

## What's here

- A cost-based environment (`evcharge/env.py`). The reward is −(energy cost + λ × kWh unmet at
  departure), and feasible rounding keeps every policy within the network limits.
- CAISO wholesale prices (real-time settlement, day-ahead forecast) and the SCE TOU EV-4 tariff
  (`evcharge/prices.py`).
- Replayed Caltech ACN-Data sessions, split by month into train (May–June), validation (July) and
  test (August 2019).
- Policies: greedy, LLF, SustainGym's MPC, our price-aware CostMPC, a robust MPC that plans for
  early departures, a stochastic MPC that uses a departure model learned from the training
  months, greedy with a rampdown cap for tapering batteries, PPO, and a perfect-foresight oracle
  that also gives a lower bound on cost.
- A paired experiment runner, a penalty sweep, scripts for tables and figures, and tests.

See [`docs/methods.md`](docs/methods.md) for how it works, [`docs/results.md`](docs/results.md)
for results, and [`docs/progress_note.md`](docs/progress_note.md) for what's left.

## Setup

Requires Python 3.10 (tested with 3.10.19 on macOS arm64).

```bash
python3.10 -m venv .venv
.venv/bin/pip install --upgrade pip
.venv/bin/pip install -r requirements.txt          # or -r requirements-lock.txt for exact versions
.venv/bin/python -m pytest -q tests
```

`requirements.txt` pins `sustaingym[evcharging]==0.1.7` (the extra is `evcharging`, not `ev`). It
also adds `setuptools<81` and `tqdm`, which SustainGym needs but doesn't declare.

### Solver

SustainGym solves a convex problem at every step (the env's action projection, and MPC), using
MOSEK by default. MOSEK has a free academic license at
https://www.mosek.com/products/academic-licenses/. Save it as `~/mosek/mosek.lic`, and don't
commit it (`*.lic` is git-ignored). Each person needs their own.

Without a license, pass `--solver CLARABEL`, which is free and already installed. Greedy and LLF
results are identical. SustainGym's MPC differs slightly because its LP has many optimal solutions
(see [`docs/mpc_compatibility.md`](docs/mpc_compatibility.md)). `evcharge/compat.py` routes
SustainGym's solver calls through our own hook and stubs out an unused `ray` import. Without it,
SustainGym crashes when there's no MOSEK license.

## Reproducing

Reruns give identical metrics.

```bash
# SustainGym's default env, unchanged: greedy vs. SustainGym MPC, 7 paired days
.venv/bin/python scripts/run_experiment.py --env default --policies greedy mpc --generator real \
    --site caltech --period "Summer 2019" --seeds 0 1 2 3 4 5 6 --out results/sustaingym_default_real_caltech_may2019_wk1
.venv/bin/python scripts/run_experiment.py --env default --policies greedy mpc --generator gmm \
    --site caltech --period "Summer 2019" --seeds 0 1 2 3 4 5 6 --out results/sustaingym_default_gmm_caltech_summer2019

# Cost env with the TOU tariff, 4 policies, May 1-30 2019 (~10 min)
.venv/bin/python scripts/run_experiment.py --env cost --price tou --policies greedy llf mpc mpc_cost \
    --generator real --site caltech --period "Summer 2019" --seeds $(seq -s ' ' 0 29) \
    --out results/cost_tou_real_caltech_may2019
```

The main experiments use CAISO prices and the date splits. The basic steps are below. Every PPO
run, the figures and the tables are listed in [`docs/methods.md`](docs/methods.md#6-reproducing).

```bash
.venv/bin/python scripts/fetch_caiso_prices.py --start 2026-04-28 --end 2026-08-30   # price data
scripts/run_baselines.sh 4                          # all non-RL runs on validation + test, ~3.5 h
.venv/bin/python scripts/train_ppo.py --arch shared --price caiso --unmet-penalty 1.0 \
    --timesteps 1500000 --n-envs 6 --n-steps 1152 --batch-size 1152 --lr 1e-4 \
    --eval-every 150000 --seed 0 --solver CLARABEL --out results/ppo/shared_caiso_lam1_seed0
.venv/bin/python scripts/run_experiment.py --env cost --price caiso --split test --policies ppo \
    --ppo-model results/ppo/shared_caiso_lam1_seed0 --solver CLARABEL --workers 4 \
    --out results/eval/caiso_test_ppo_lam1_seed0
```

Rough time per simulated day on an Apple M4 Pro with one worker and MOSEK (CLARABEL is about 3×
slower for the MPCs):

| policy | s/day |
|---|---|
| greedy | 0.6 |
| LLF | 0.9 |
| SustainGym MPC | 2 |
| CostMPC / robust MPC (12 h horizon) | 14 |
| stochastic MPC (12 h horizon) | ~50 with CLARABEL (not timed with MOSEK) |
| oracle (one LP per day) | 1.5 |
| PPO (inference) | 2 |

## Options

**Environment (`--env`)**
- `default` is SustainGym's `EVChargingEnv`, unchanged. Its reward is profit − carbon cost −
  violation penalty. It rounds pilots to the nearest allowed value after projection, which can go
  over the network limits.
- `cost` is our `CostEVChargingEnv`. It adds the current price and a 12 h price forecast to the
  observation, and its reward is −(energy cost + `--unmet-penalty` × kWh unmet at departure).
  Energy cost and the penalty are logged separately. It uses feasible rounding for every policy:
  round down to allowed pilots, then add capacity back wherever the network constraints still hold.
  Prices are aligned to the actual session date (see [`docs/env_notes.md`](docs/env_notes.md)).

**Policies (`--policies`)**
- `greedy`: SustainGym's `GreedyAlgorithm`. Asks for the max pilot for every EV with demand, and
  the env's projection shares out the capacity.
- `llf`: acnportal's least-laxity-first, the version Lee et al. compare against. Laxity is
  (estimated departure − t) minus the remaining A·periods divided by the max pilot.
- `mpc`: SustainGym's `MPC`, which maximizes profit − carbon over `--lookahead` (default 1 h).
- `mpc_cost`: our `CostMPC` in `evcharge/policies.py`, in the style of ASA-PM. It minimizes
  forecast energy cost + unmet penalty over `--cost-lookahead` (default 12 h), with small
  tie-break terms, using estimated departures only.
- `mpc_robust`: CostMPC planning against the estimated departure minus `--departure-margin-min`.
- `mpc_stoch`: CostMPC where each planned kWh counts by the probability that the EV is still
  plugged in then, from a departure model fitted on the training days (`evcharge/departures.py`).
  Also uses rampdown. `mpc_stoch_nord` is the same without rampdown.
- `greedy_rd`: greedy, but an EV whose battery is tapering (it drew more than 1 A below its pilot
  last interval) gets its pilot capped near what it actually draws, so other EVs can use the rest.
- `ppo`: a trained MaskablePPO policy, loaded with `--ppo-model <train_ppo.py output dir>`.
- `oracle`: the perfect-foresight schedule from `evcharge/oracle.py`. It is not an online policy,
  since it uses actual departures and realized prices. Its runs also record the lower bound.

All online policies get the same information: remaining demand, estimated departures, the observed
price and the price forecast. `mpc_stoch` also uses each session's arrival time, and rampdown uses
the metered current of the last interval. None of them sees actual departures or future arrivals.

**Days**: `--split train|val|test` runs a date split (`evcharge/splits.py`). `--seeds` picks days
directly, where seed *s* is `period_start + s` (seeds 0–29 of "Summer 2019" are May 1–30, 2019).

**Sessions (`--generator`)**
- `real` replays historical ACN-Data sessions bundled with SustainGym.
- `gmm` samples synthetic sessions from SustainGym's GMM fitted to ACN-Data.

**Prices (`--price`)**
- `caiso`: CAISO LMPs at `DLAP_SCE-APND` (`data/caiso/`, downloaded by
  `scripts/fetch_caiso_prices.py`). Charging is settled at the real-time 5-min price. Policies see
  the last real-time price and the day-ahead forecast as published by 14:00 the day before. OASIS
  no longer has 2019 prices, so each 2019 day uses the 2026 day exactly 365 weeks later, which has
  the same weekday.
- `tou`: the SCE TOU EV-4 summer tariff from Lee et al. (2021), Table III. Weekdays are $0.056/kWh
  off-peak (23–8 h), $0.092 mid-peak (8–12 and 18–23 h) and $0.267 peak (12–18 h). Weekends are
  $0.056 all day. There is no demand charge.

## Outputs

Each run writes one directory:

| file | contents |
|---|---|
| `episodes.csv` | one row per (policy, day) with all the metrics below |
| `evs.csv` | one row per EV: arrival, actual and estimated departure (5-min periods since midnight), requested, delivered and unmet kWh |
| `steps.csv` | one row per step: reward, active EVs, total pilot and charging current (A), current over the limits (A), MOER, price |
| `run_config.json` | arguments, exact command, time, package versions, git commit |

**Metrics**
- `requested_kwh` (capped at 100 kWh per EV by SustainGym), `delivered_kwh`, and `unmet_kwh`, the
  sum of max(0, requested − delivered) at departure. Unmet energy is the main service metric.
- `served_frac_tol1` is the share of EVs within 1 kWh of their request (our main served metric).
  `served_frac_tol0.1` uses 0.1 kWh instead and is very sensitive, because the battery model tapers
  above 80% charge.
- `max_deliverable_kwh_no_network` is the sum of min(requested, time plugged in × 32 A). It is an
  upper bound that ignores network limits and taper.
- `energy_cost_usd` is the sum of delivered kWh × price (no losses are modeled).
  `avg_price_paid_usd_per_kwh` is energy cost divided by delivered kWh, and it tells charging at
  cheaper times apart from just delivering less. `total_cost_usd` = energy cost +
  `unmet_penalty_usd`.
- SustainGym's own reward terms are `return`, `profit_usd`, `carbon_cost_usd`, `excess_charge_usd`
  and `emissions_kg_co2` (kWh × MOER). They are not electricity cost.
- `excess_current_A_periods` and `n_violation_steps` count network-limit violations. They must be 0
  under feasible rounding, and the runner checks this.
- `llf_steps_modified_by_env` counts steps where the env's projection or rounding changed LLF's
  allocation.
- Solver counts (`n_solves`, `n_non_optimal_solves`, `solver_statuses`) and timings (`reset_s`,
  `episode_s`).

**Automatic checks.** Every policy gets identical inputs on each day, checked with a hash of the
sessions (including actual and estimated departures), MOER and prices. Each episode must run 288
steps and terminate, with finite values. Delivered energy must match the simulator's charging
rates × 0.017333 kWh/(A·period), and the env's unmet-energy accounting must match the final EV
records. There must be zero violations under feasible rounding.

## Layout

```
evcharge/compat.py             solver hook and ray stub (import before sustaingym)
evcharge/env.py                CostEVChargingEnv: prices, cost reward, feasible rounding
evcharge/prices.py             price models: TOU tariff, CAISO
evcharge/splits.py             train / validation / test date splits
evcharge/policies.py           LLF (acnportal wrapper), CostMPC, robust and stochastic MPC, rampdown
evcharge/departures.py         departure model fitted on the training days
evcharge/oracle.py             perfect-foresight schedule and lower bound
evcharge/rl.py                 PPO observation encoding, training env, shared per-charger policy
scripts/fetch_caiso_prices.py  CAISO OASIS download with completeness checks
scripts/run_experiment.py      paired experiment runner
scripts/run_baselines.sh       every non-RL run, in order
scripts/train_ppo.py           PPO training with validation-based checkpoint selection
scripts/make_tables.py         Markdown tables from saved runs
scripts/make_figures.py        paper figures from saved runs
tests/                         unit and pipeline tests
data/caiso/                    CAISO price file and completeness checks (raw downloads are git-ignored)
docs/                          methods, results, status, env notes, MPC comparison
results/eval/                  evaluation runs on validation and test days
results/ppo/                   PPO training runs (models, validation curves, logs)
results/                       also the SustainGym-default and TOU runs on May 2019
figures/                       paper figures (PDF and PNG)
```

`results/scratch/` is git-ignored.
