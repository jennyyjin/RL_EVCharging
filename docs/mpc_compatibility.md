# Compatibility note: SustainGym `MPC` vs. Lee et al. (2021) Adaptive Scheduling Algorithm

Reference: Z. Lee et al., "Adaptive Charging Networks: A Framework for Smart Electric Vehicle Charging,"
IEEE Trans. Smart Grid 12(5), 2021 (arXiv:2012.02636, read in its HTML v1). Paper section and
equation numbers below refer to that version.
Implementation: `sustaingym/algorithms/evcharging/baselines.py`, class `MPC` (sustaingym 0.1.7).

## What SustainGym's MPC solves (every 5-minute step)
- Variables: normalized rates `traj[i, τ]` ≥ 0 for each of the 54 stations and τ = 0..L−1. Default
  L = 12 (1 h). The maximum is L ≤ `moer_forecast_steps` ≤ 36, i.e. 3 h.
- Objective: maximize Σ traj × 32 A × (profit factor) − Σ traj·MOER_forecast × 32 A × (carbon factor).
  This is linear. It contains no electricity price.
- Constraints:
  - (a) `traj ≤ mask`: zero after the **estimated** departure. An EV whose estimate has already
    passed is assumed to stay one more step.
  - (b) Σ_τ traj ≤ remaining demand (kWh → normalized units).
  - (c) a three-phase SOC magnitude constraint at every τ.
  - Rates are capped at 1, i.e. 32 A.
- Action: only `traj[:, 0]`, the first step, is applied (receding horizon). The env then projects it
  again and rounds it to allowed pilots.
- Information: current demands, estimated departures, and a MOER forecast. It does not see future
  arrivals or actual departures, so as an online controller it is **comparable to greedy and LLF**.

## Matches with the paper's ASA (Sec. V, Alg. 1, Eq. 4–5)
| Aspect | Paper | SustainGym MPC |
|---|---|---|
| Receding horizon, apply first step, re-solve each 5-min period | yes (Alg. 1; Sec. VI-B) | yes |
| Rate bounds and zero after departure (5a, 5b) | yes | yes (with estimated departure) |
| Energy as an inequality, Σ r ≤ e (5c) | yes | yes |
| Three-phase network constraint as SOC magnitude (Eq. 1) | yes | yes (same `magnitude_constraint` form) |
| Uses driver-reported estimates rather than actual departures | estimates come from the app (Sec. III); how the simulations use them is not stated | estimates |

## Differences
1. **Objective.** The paper's ASA-QC uses u^QC (charge sooner) + 1e-12·u^ES (equal sharing).
   ASA-PM uses u^EC (revenue − time-varying energy cost) + u^DC (demand charge) + 1e-4·u^QC +
   1e-12·u^ES. SustainGym uses profit − carbon cost. It has **no energy price, no demand charge, no
   charge-sooner term and no equal-sharing regularizer.**
2. **Non-unique optimum.** Without u^QC and u^ES, the per-amp objective weight at a given τ is the
   same for every EV, and is nearly flat across τ. The LP therefore has many optimal schedules, and
   the applied first step depends on the solver. We observed this: on the same inputs, MOSEK and
   Clarabel gave MPC energy totals that differed by up to 1.2 kWh/day and different completion
   rates, while greedy was identical under both. The paper adds u^ES explicitly to make the solution
   unique.
3. **Horizon.** The paper uses up to 12 h (Sec. VI-B). SustainGym uses 1 h by default, capped at 3 h
   by the MOER forecast length. With a 1 h window, MPC cannot plan around evening and overnight
   price differences.
4. **Discrete pilots and feasibility after rounding.** The paper relaxes pilot discreteness,
   requires r_i(0) ≥ minimum nonzero pilot, then **rounds down** and **reclaims** capacity greedily
   while keeping the schedule feasible (Sec. V-D). SustainGym has no minimum-rate constraint, and the
   env **rounds to nearest** after projection. That produces real network violations: MPC averaged
   4.9 violating steps per day on the replayed Summer 2019 week, against 0.9 for greedy.
5. **No battery-tail handling.** The paper's rampdown heuristic (Sec. V-E) has no counterpart in
   SustainGym. MPC can therefore allocate current that a tapering battery cannot absorb, and that
   share of network capacity goes unused. This is a structural difference; we have not measured how
   large the effect is.
6. **No non-completion penalty.** Neither configured paper objective uses u^NC, and neither does
   SustainGym. Our proposal needs an explicit unmet-energy penalty.

## Can we reuse the existing MPC directly?

_Status (Milestone 2): changes 1-4 below are implemented as `evcharge.policies.CostMPC`, with feasible rounding in `evcharge.env`. Results are in `docs/results.md`._
- **For the default-environment smoke comparison: yes.** That is what `docs/results.md` reports.
- **As the TA-requested "MPC scheduler of Lee et al." for our cost objective: no, not as is.** The
  minimum changes, each small and contained in our own subclass, would be:
  1. **Objective:** replace profit − carbon with −Σ_τ price_forecast(τ) × energy(τ) − λ_unmet ×
     (projected unmet energy at estimated departure), plus 1e-4·u^QC and 1e-12·u^ES as in ASA-PM.
     This matches our task and makes the optimum unique.
  2. **Price forecast:** pass in a price forecast that uses only information available at time t,
     the same information every online policy receives.
  3. **Horizon:** allow a longer horizon (up to 12 h) that is independent of `moer_forecast_steps`.
  4. **Feasibility:** add the minimum-pilot constraint, plus round-down and reclamation (or a
     feasible rounding step in the env), so that applied actions satisfy the network constraints.
     Apply the same fix for every policy so that comparisons stay fair.
  5. **Optional:** a demand-charge term. It is in the paper's ASA-PM but not in our proposal, so this
     needs a team decision.

We do not claim to reproduce the paper. Its tariff (SCE TOU EV-4), demand charge, 12 h horizon and
post-processing are not in SustainGym, and several parameters are not stated in the paper: T, α,
P̂ and the rampdown thresholds.

The paper does not define LLF (it cites ACN-Sim's implementation, Sec. VI-C). Our LLF will use
slack = estimated time to departure − remaining kWh ÷ (max rate × kWh per A·period), in 5-min periods.
