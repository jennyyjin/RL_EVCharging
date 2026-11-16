# Progress note

Last updated: 2026-11-16, at git base commit `538b984` with uncommitted changes. Deadlines have not been provided, so there are no dates here.

## Team decisions (2026-11-16, Jiaxin; Jenny to confirm)
- **Primary service metric:** total unmet energy (kWh).
- **"Served" EV:** unmet ≤ 1 kWh. The 0.1 kWh figure is also reported, as a sensitivity check.
- **Prices:** a clearly labelled TOU tariff for now; switch to CAISO market prices for final results.
- **Network violations:** fixed with feasible rounding, applied to every policy.
- **Demand charge:** none.

## Completed
**Milestone 1: default environment.**
- **Setup:** reproducible env (Python 3.10.19, `sustaingym[evcharging]==0.1.7`, lock file); MOSEK license verified; a free-solver path.
- **Inspection:** observation/action/units, reward, constraint enforcement and seeding (`docs/env_notes.md`).
- **Baselines:** SustainGym greedy and MPC run on paired days.
- **MPC comparison:** SustainGym's MPC compared with the ASA formulation in Lee et al. 2021 (`docs/mpc_compatibility.md`).

**Milestone 2: cost task, with the TOU stand-in.**
- `CostEVChargingEnv` (`evcharge/env.py`):
  - price observation and a 12 h price forecast;
  - reward = −(energy cost + $1/kWh × unmet at departure), with the two parts logged separately;
  - prices aligned to the true session date;
  - **feasible rounding**, which removes every network violation;
  - unit tests in `tests/test_core.py`.
- **LLF:** acnportal's ACN-Sim implementation, the one Lee et al. use, fed only estimated departures.
  - Over 4,752 charging steps, the env's projection and rounding changed LLF's allocation **0 times**.
- **CostMPC:** a price-aware MPC in the style of ASA-PM.
  - 12 h horizon; objective = energy cost + unmet penalty + tie-breaks; estimated departures only.
- **Evaluation:** 30 paired days of replayed Caltech sessions (2019-05-01..30, 761 EVs) for greedy,
  LLF, SustainGym MPC and CostMPC.
  - All 120 episodes passed the invariant checks: identical inputs, 288 steps, energy and penalty
    accounting, zero violations.

## Observed results
TOU tariff (**not CAISO**). Full tables: `docs/results.md`.

| policy | energy cost $/day | avg price paid $/kWh | unmet kWh (30 days) | served (≤1 kWh) | total cost $/day | Δ total cost vs greedy $/day |
|---|---|---|---|---|---|---|
| greedy | 54.52 | 0.1469 | 1806.5 | 0.821 | 114.73 | — |
| LLF | 54.52 | 0.1470 | 1815.9 | 0.821 | 115.06 | +0.32 ± 0.38 |
| SustainGym MPC | 55.50 | 0.1507 | 1889.3 | 0.788 | 118.47 | +3.74 ± 0.96 |
| CostMPC | **52.02** | **0.1440** | 2100.9 | 0.758 | 122.05 | +7.32 ± 1.20 |

1. **CostMPC lowers energy cost**: −$2.50 ± 0.51/day, lower than greedy on 27 of 30 days.
   - It also pays a lower average price per kWh (0.1440 vs 0.1469).
   - **But it delivers 9.8 ± 1.6 kWh/day less.** Its total cost is therefore higher on 28 of 30
     days. Part of its saving is simply delivering less.
2. **Why CostMPC loses:** it postpones charging to cheaper periods, planning around *estimated*
   departures.
   - 17% of drivers leave more than 15 min before their estimate.
   - Every EV where CostMPC fell short of greedy by more than 0.5 kWh had left 0.5–3.25 h early.
     These were checked on 2 days.
   - **This is exactly the uncertainty our project targets.** A policy that hedges against early
     departure (RL, or a robust MPC) has a concrete gap to close.
3. **Greedy is a strong baseline under this tariff.** Most Caltech sessions arrive in the
   morning, before the 12:00 peak. Charging immediately is therefore already fairly cheap and also
   safest. LLF ≈ greedy.
4. **LLF sits at the 0.1 kWh tolerance edge.** At 1 kWh, LLF serves the same share as greedy
   (0.821). At 0.1 kWh it serves only 0.612, against 0.767 for greedy.
   - 159 LLF sessions end 0.1–1 kWh short (median 0.118 kWh), against 41 for greedy.
   - This is consistent with acnportal capping each EV at its remaining demand in A·periods. Once
     the remainder is below the 6 A minimum pilot, no allowed rate fits and the EV gets 0.
5. **SustainGym's MPC (profit − carbon) is worse than greedy on every cost metric.** It optimizes
   a different objective, so it is kept only as a reference.
6. **Default environment (Milestone 1, unchanged):** greedy delivered 2746.9 kWh against 2718.5 for
   SustainGym MPC over the replayed week. Default reward 9.99 vs 9.97 $/day.

## Blockers
None. Open questions for the team:
1. **CAISO prices.**
   - Which node: a SCE-area node or the DLAP near Pasadena?
   - Day-ahead as the forecast with real-time as settlement, or day-ahead only?
   - Real-time prices can be negative. How should we treat them?
2. **Size of the unmet penalty** (currently $1/kWh). It sets the cost/service trade-off. A
   sensitivity sweep is cheap.
3. **Robust MPC variant** (for example, planning with a deadline earlier than the driver's
   estimate)? It would be a stronger non-RL baseline. It is not in the TA's list.

## Next steps (dependency order)
1. **CAISO OASIS price ingestion.** Align prices to America/Los_Angeles, record units ($/MWh → $/kWh)
   and the missing-data rule, and build an honest forecast (for example, day-ahead for real-time).
   Replace TOU for the main results.
2. **Unmet-penalty sensitivity**, plus more evaluation days.
3. **Train/validation/test split by date.** Proposal: Summer 2019 May–June train, July validation,
   August test. The May evaluation days above would then fall in the training period, so final
   comparisons must be rerun on the test days.
4. **PPO setup:**
   - observation preprocessing (54 stations × features + price forecast);
   - action discretization or continuous output through the existing projection and feasible rounding;
   - reward scaling;
   - no access to actual departures or realized future prices.
5. **PPO training and evaluation** against greedy, LLF and CostMPC on the test days.
