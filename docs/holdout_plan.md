# Fall 2019 hold-out evaluation: plan

Written 2026-12-04, **before** any hold-out run. The smoke test only checked plumbing:
three days, greedy vs stochastic MPC, `results/scratch/`. Results go in `holdout_results.md`.

## Why
On the August test days, the stochastic MPC beat greedy by $1.51 ± 0.78/day (p = 0.06). On about
half of those days every policy gives the same result, because the network is not congested. 31 days
is too few to tell whether the gain is real. We had already looked at the August results, so more
evidence has to come from days nobody has used.

## Data
- **Sessions:** Caltech, SustainGym period "Fall 2019". Hold-out = 2019-09-01 .. 2019-12-04,
  excluding 11-02 .. 11-04, which leaves **92 days** (`evcharge/splits.py`, `--split holdout`).
- **Excluded days:**
  - 11-02 .. 11-04: their price episodes need 2026-11-01, the 25 h DST day, which `CAISOPrice`
    skips.
  - 12-05 onward: no prices yet.
  - This was decided from price availability only, before any results.
- **Prices:** CAISO `DLAP_SCE-APND`, same 365-week mapping (2026-08-30 .. 2026-12-02), downloaded
  2026-12-04: `data/caiso/caiso_DLAP_SCE-APND_2026-08-28_2026-12-04.csv`.
- **Frozen, unchanged from the August run:**
  - every policy, unchanged;
  - departure model fitted on May–June 2019;
  - robust-MPC margin of 120 min, chosen on July;
  - PPO checkpoint `results/ppo/shared_caiso_lam1_seed0`;
  - solver CLARABEL, feasible rounding.
- **Nothing is refitted or tuned on Fall data.**

Fall is a different season than training (May–June), with different traffic, prices and term-time
driving patterns. So this also tests whether the departure model transfers.

## Runs (`scripts/run_holdout.sh`)
1. **Main setting** (CAISO, λ = $1/kWh): greedy, llf, mpc, mpc_cost, mpc_robust (120 min),
   greedy_rd, mpc_stoch, mpc_stoch_nord, oracle, ppo.
2. **Penalty sweep** (CAISO, λ = 0.5, 0.25, 0.1): greedy, llf, greedy_rd, mpc_stoch, oracle.
   CostMPC and robust MPC are left out to save compute, since they were the weakest MPCs in
   August.
3. **TOU** (λ = 1): greedy, llf, mpc_cost, greedy_rd, mpc_stoch, oracle.

## Analysis
All comparisons are paired by day and use total cost ($/day).

- **Primary (H1):** stochastic MPC vs greedy, CAISO, λ = 1, on the 92 hold-out days.
  - Report the mean difference ± s.e., a two-sided paired t-test, a Wilcoxon signed-rank test, a
    95% bootstrap CI (10,000 resamples of days, seed 0), and days lower / higher / tied.
  - **H1 is supported if the t-test gives p < 0.05 and the mean is negative.**
- **Secondary (each reported the same way, no multiplicity correction, labelled secondary):**
  - **H2:** greedy + rampdown vs greedy.
  - **H3:** stochastic MPC vs greedy + rampdown, i.e. whether the departure model adds anything
    beyond rampdown.
  - **H4:** the same three comparisons, pooled over August test + hold-out (123 days).
  - **H5:** the penalty sweep and TOU rows. These are descriptive.
- **Descriptive:** results split by how busy the day is, using tertiles of the day's EV count
  (`n_evs`). This measure doesn't depend on any policy. Also report how many days all policies
  tie, i.e. are within $0.01. This only helps explain the results; it is not a test.

Whatever the outcome, we report all of the above. If H1 fails, the report says that the August
gain did not replicate on Fall 2019.
