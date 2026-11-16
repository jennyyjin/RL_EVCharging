# SustainGym `EVChargingEnv` inspection notes (sustaingym 0.1.7)

Source read from the installed package under `.venv/lib/python3.10/site-packages/sustaingym/`
(`envs/evcharging/env.py`, `event_generation.py`, `algorithms/evcharging/baselines.py`, `envs/utils.py`)
and from `acnportal/acnsim/simulator.py`. Line references are to those files.

## Episode and time
- An episode is one simulated day: 288 steps of 5 minutes each (`TIMESTEP_DURATION = 5`).
  Every smoke episode ran exactly 288 steps and ended with `terminated=True`. `truncated` is always `False`.
- **Caltech site:** 54 EVSEs (`num_stations = 54`) and 8 aggregate network constraints (three-phase,
  `cn.constraint_matrix` has shape 8×54).

## Observation (dict)
| key | shape | units / meaning |
|---|---|---|
| `timestep` | 1 | t / 288 (fraction of day) |
| `est_departures` | 54 | **estimated** departure minus current t, in 5-min periods. 0 if no EV is plugged in. Can be negative when the EV overstays its estimate. |
| `demands` | 54 | remaining requested energy, kWh (`session_info.remaining_demand`) |
| `prev_moer` | 1 | current marginal CO2 emission rate, kg CO2/kWh |
| `forecasted_moer` | k (default 36) | MOER forecast for the next k steps, kg CO2/kWh, from bundled SGIP CAISO SCE data |

**Actual departures are not observed.** The environment shows only the driver-estimated departure.
Neither trace generator sets estimated departure equal to actual departure: in the inspected episodes,
0% of sessions had them equal. There is **no electricity price** anywhere in the observation or the
reward.

## Action
- `Box(0, 1, shape=(54,))` is a normalized pilot signal for each EVSE, multiplied by 32 A (`ACTION_SCALE_FACTOR`).
- Processing order inside `step()` (`_to_schedule`):
  1. **Projection** (because `project_action_in_env=True`). This solves an L2 projection onto
     {rate ≤ min(1, remaining demand), three-phase magnitude constraints}, a second-order-cone (SOC)
     problem solved by MOSEK.
  2. **Rounding to allowed pilots, after projection.** One EVSE type uses {0, 8, 16, 24, 32} A
     (`np.round(a/8)*8`). The other uses {0} ∪ {6..32} A (values below 6 A become 0, the rest are rounded).
  3. The simulator applies the schedule. **If it is infeasible, acnportal only issues a warning and
     applies it anyway** (`simulator.py` `_update_schedules`). SustainGym hides that warning when
     `verbose < 2`.
- Consequence: rounding *after* projection can push a projected-feasible action above a network
  constraint. We observed this in practice: up to 10 violating steps per day for MPC, with a median
  of 8 A over the limit (see `docs/results.md`). The only penalty is
  `VIOLATION_WEIGHT = $0.001/kWh`, which is negligible. The env therefore does **not** strictly
  enforce network constraints. **Fixed in `CostEVChargingEnv`** (`rounding='feasible'`): round-down plus reclamation, as in Lee et al.,
  Sec. V-D. Applied to every policy. The runner asserts that violations are zero.
- The battery is `Linear2StageBattery`, with an initial charge of 100 − requested kWh and a 100 kWh
  capacity. Above 80% state of charge, its maximum rate tapers. Since requests fill the battery to
  100%, many sessions end a few hundredths of a kWh short even under greedy. That is why the
  completion rate depends heavily on the tolerance.

## Reward (per step, in $)
`reward = profit − carbon_cost − excess_charge` (`_get_reward`):
- `profit` = delivered kWh × $0.03/kWh (a revenue of $0.15/kWh times a 20% margin).
- `carbon_cost` = delivered kWh × MOER (kg/kWh) × $30.85 per tonne.
- `excess_charge` = network-constraint excess current × kWh conversion × $0.001/kWh.
- **This is not electricity cost.** Charging is profitable whenever MOER < about 0.97 kg/kWh.
  There is **no penalty for energy left unmet at departure.** Unmet energy only reduces profit.
- Energy conversion: 1 A for 1 period = 208 V × 5 min = 0.017333 kWh (`A_PERS_TO_KWH`). We verified
  every episode that the EV records' `energy_delivered` equals the sum of the simulator charging
  rates times this constant, to within 1e-6 relative.

## Data generators (bundled, no external download)
- `RealTraceGenerator(site, period, sequential=True, seed=s)` **replays historical ACN-Data sessions**
  for the day `period_start + s` (bundled `data/evcharging/acn_data/*.csv.gz`). It keeps only claimed
  sessions, meaning those with a user-supplied energy request and estimated departure.
- `GMMsTraceGenerator(site, period, seed=s)` **samples synthetic sessions** from a 30-component GMM
  fitted to ACN-Data, together with the empirical daily count and station usage. These are not
  historical sessions.
- Default periods are Summer 2019 (2019-05-01 to 08-31), Fall 2019, Spring 2020 and Summer 2021.

### Seeding and paired inputs
- `env.reset(seed=s)` reseeds the generator. For GMM traces it also sets `gmm.random_state`.
  Re-running the same command gave byte-identical metrics.
- Our runner builds a fresh env for each (policy, seed). It hashes the session tuples (arrival, actual
  departure, estimated departure, requested kWh, station), the MOER array and the simulation day, and
  asserts that the hashes match across policies. Session IDs are `uuid4` values and are random, so
  they are excluded from the hash. They do not affect dynamics.

### Quirks to fix before adding prices
1. **Day offset in real replay.** `get_event_queue()` builds sessions from `self.day`, then advances
   the day *before* `reset()` loads MOER and sets the simulator start. Sessions therefore come from
   day D, while MOER and the simulator clock come from day D+1. This matters as soon as we align
   prices with sessions. Our outputs record both (`session_day`, `moer_sim_day`).
2. **Timezone.** `to_la_dt` produces a UTC−07:53 offset, the classic pytz LMT bug from `replace(tzinfo=...)`.
   Harmless for the current default-environment metrics, but price alignment must use proper
   `America/Los_Angeles` localization.
3. **Unmet-energy accounting.** Episodes end after the last departure. Unmet energy at departure is
   computed from the EV objects (`requested_energy − energy_delivered`). The env does not report it.

## Solver use
- MOSEK is used in both the projection (every step, all policies) and the MPC problem.
- SustainGym's `solve_mosek` falls back to ECOS only on `cp.SolverError`. A missing license raises
  `mosek.Error`, and ECOS is not installed with cvxpy 1.7.5, so without a license the env crashes.
  `evcharge/compat.py` replaces the function. It makes the same MOSEK call (`warm_start=True`),
  counts statuses, and raises instead of entering `pdb`. Every smoke solve returned `optimal`.
- `--solver CLARABEL` works without a license:
  - greedy results were identical to MOSEK;
  - MPC results differed slightly (up to 1.2 kWh/day), because the MPC LP has non-unique optima (see
    `mpc_compatibility.md`).
