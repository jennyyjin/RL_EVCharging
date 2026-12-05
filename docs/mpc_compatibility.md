# SustainGym's `MPC` vs. Lee et al. (2021)

Reference: Z. Lee et al., "Adaptive Charging Networks: A Framework for Smart Electric Vehicle
Charging," IEEE Trans. Smart Grid 12(5), 2021 (arXiv:2012.02636, HTML v1). Section and equation
numbers below are from that version. The SustainGym code is the `MPC` class in
`sustaingym/algorithms/evcharging/baselines.py` (sustaingym 0.1.7).

## What SustainGym's MPC solves

At every 5-minute step, it optimizes normalized rates `traj[i, τ] ≥ 0` for the 54 stations over a
horizon of L steps (default 12, i.e. 1 h, and at most the 36-step MOER forecast, i.e. 3 h). The
objective is linear: charging profit minus forecast carbon cost. There is no electricity price.
The constraints are:

- rates are zero after the estimated departure. An EV that has stayed past its estimate is
  assumed to stay one more step;
- total energy over the horizon is at most the remaining demand;
- the three-phase magnitude constraint holds at every τ;
- rates are at most 1 (32 A).

Only the first step `traj[:, 0]` is applied, and the env then projects and rounds it again. The MPC
sees current demands, estimated departures and the MOER forecast, but not future arrivals or
actual departures, so it's a fair comparison with greedy and LLF.

## Where it matches the paper's ASA (Sec. V, Alg. 1, Eq. 4–5)

| | paper | SustainGym MPC |
|---|---|---|
| receding horizon, re-solved every 5 min | yes (Alg. 1, Sec. VI-B) | yes |
| rate bounds, zero after departure (5a, 5b) | yes | yes, using estimated departure |
| energy as an inequality, Σ r ≤ e (5c) | yes | yes |
| three-phase constraint as an SOC magnitude (Eq. 1) | yes | yes, same `magnitude_constraint` |
| estimated vs. actual departures | estimates come from the app (Sec. III); the simulations don't say | estimates |

## Where it differs

1. **Objective.** ASA-QC uses u^QC (charge sooner) + 1e-12·u^ES (equal sharing). ASA-PM uses u^EC
   (revenue − time-varying energy cost) + u^DC (demand charge) + 1e-4·u^QC + 1e-12·u^ES. SustainGym
   uses profit − carbon, with no energy price, demand charge, charge-sooner term or equal-sharing
   term.
2. **The optimum isn't unique.** Without u^QC and u^ES, every EV has the same objective weight at a
   given τ, and the weights are nearly flat across τ. So the LP has many optimal schedules, and which
   first step gets applied depends on the solver. On the same inputs, MOSEK and CLARABEL gave MPC
   energy totals up to 1.2 kWh/day apart, while greedy was identical under both. The paper adds
   u^ES specifically to make the solution unique.
3. **Horizon.** The paper uses up to 12 h (Sec. VI-B). SustainGym defaults to 1 h, capped at 3 h by
   the MOER forecast. With 1 h, MPC can't plan around evening or overnight price differences.
4. **Rounding and feasibility.** The paper relaxes discrete pilots, requires a minimum nonzero
   pilot, then rounds down and greedily adds capacity back while staying feasible (Sec. V-D).
   SustainGym has no minimum rate and rounds to the nearest pilot after projection, which causes
   real violations: 4.9 violating steps per day for MPC on the replayed Summer 2019 week, vs. 0.9
   for greedy.
5. **No battery-tail handling.** The paper's rampdown heuristic (Sec. V-E) has no counterpart, so
   MPC can assign current that a tapering battery can't absorb, and that capacity is wasted. Greedy
   has the same problem. Adding a simple rampdown cap to greedy saves $0.41/day on our test days
   (see `methods.md`, Rampdown).
6. **No unmet-energy penalty.** Neither the paper's configured objectives nor SustainGym use u^NC.
   Our task needs one.

## What we did about it

SustainGym's MPC is fine for the default-environment comparison, but not as the "MPC of Lee et al."
for our cost objective. We kept it as a reference and wrote `CostMPC` (`evcharge/policies.py`) with
the following changes:

1. The objective is forecast energy cost + λ × projected unmet energy at the estimated departure,
   plus the u^QC and u^ES tie-breaks as in ASA-PM. This matches our task and makes the optimum
   unique.
2. The price forecast only uses information available at time t, the same as every other online
   policy gets.
3. The horizon is up to 12 h and independent of the MOER forecast.
4. Feasibility after rounding is handled in the env (feasible rounding), for every policy.

We left out the demand charge, since it isn't part of our problem. We don't claim to reproduce
the paper: its tariff setup, demand charge and post-processing aren't in SustainGym, and several
parameters aren't stated (T, α, P̂ and the rampdown thresholds).

The paper doesn't define LLF itself; it cites ACN-Sim's implementation (Sec. VI-C). We use that
same implementation (`least_laxity_first` in acnportal), with laxity = (estimated departure − t)
− remaining A·periods ÷ max pilot, in 5-minute periods.
