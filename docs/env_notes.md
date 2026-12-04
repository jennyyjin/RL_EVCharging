# Notes on SustainGym's `EVChargingEnv` (sustaingym 0.1.7)

These notes come from reading the installed source in `.venv/lib/python3.10/site-packages/sustaingym/`
(`envs/evcharging/env.py`, `event_generation.py`, `algorithms/evcharging/baselines.py`,
`envs/utils.py`) and `acnportal/acnsim/simulator.py`.

## Episodes

An episode is one day: 288 steps of 5 minutes (`TIMESTEP_DURATION = 5`). Every episode we ran
lasted exactly 288 steps and ended with `terminated=True`. `truncated` is always `False`. The
Caltech site has 54 EVSEs and 8 three-phase network constraints (`cn.constraint_matrix` is 8×54).

## Observation

| key | shape | meaning |
|---|---|---|
| `timestep` | 1 | t / 288 |
| `est_departures` | 54 | estimated departure minus t, in 5-min periods. 0 if nothing is plugged in, negative if the EV has stayed past its estimate |
| `demands` | 54 | remaining requested energy, kWh |
| `prev_moer` | 1 | current marginal emissions rate, kg CO2/kWh |
| `forecasted_moer` | k (default 36) | MOER forecast for the next k steps, from bundled SGIP CAISO SCE data |

The env only shows the driver's estimated departure, never the actual one. The two never matched
in any session we looked at. There is no electricity price in either the observation or the
reward. Our `CostEVChargingEnv` adds one.

## Action

The action is a `Box(0, 1, shape=(54,))` pilot signal per EVSE, scaled by 32 A. Inside `step()`
(`_to_schedule`) it goes through three stages:

1. Projection onto {rate ≤ min(1, remaining demand), three-phase constraints}. This is an L2
   projection solved as an SOC problem with MOSEK.
2. Rounding to allowed pilots, after projection. One EVSE type allows {0, 8, 16, 24, 32} A. The
   other allows 0 or 6–32 A, so anything below 6 A becomes 0.
3. The simulator applies the schedule. If the schedule is infeasible, acnportal only warns and
   applies it anyway (`simulator.py`, `_update_schedules`). SustainGym hides that warning unless
   `verbose >= 2`.

So rounding after projection can push a feasible action over a network limit, and it does. We saw
up to 10 violating steps per day for MPC, with a median of 8 A over the limit. The only penalty is
`VIOLATION_WEIGHT = $0.001/kWh`, which is negligible, so the network limits aren't really enforced.
`CostEVChargingEnv` fixes this with feasible rounding (`rounding='feasible'`): round down, then add
capacity back while the constraints hold, as in Lee et al. Sec. V-D. It applies to every policy, and
the runner checks that violations are zero.

The battery model is `Linear2StageBattery`, with 100 kWh capacity and an initial charge of 100 −
requested kWh. Its max rate tapers above 80% charge. Since requests fill the battery to 100%, many
sessions end a few hundredths of a kWh short even under greedy. That's why the served fraction
depends so much on the tolerance.

## Reward (per step, $)

`reward = profit − carbon_cost − excess_charge` (`_get_reward`), where:

- `profit` = delivered kWh × $0.03/kWh (revenue of $0.15/kWh at a 20% margin);
- `carbon_cost` = delivered kWh × MOER × $30.85 per tonne;
- `excess_charge` = excess current over the network limits × kWh conversion × $0.001/kWh.

This is not electricity cost. Charging is profitable whenever MOER is below about 0.97 kg/kWh, and
there is no penalty for energy left unmet at departure; unmet energy just means less profit.

1 A for one period is 208 V × 5 min = 0.017333 kWh (`A_PERS_TO_KWH`). In every episode, we checked
that each EV's `energy_delivered` equals the sum of its simulator charging rates times this
constant, to within 1e-6.

## Data generators

Both are bundled, with no download needed.

- `RealTraceGenerator(site, period, sequential=True, seed=s)` replays historical ACN-Data sessions
  for day `period_start + s` (from `data/evcharging/acn_data/*.csv.gz`). It keeps only claimed
  sessions, i.e. ones with a user-entered energy request and estimated departure.
- `GMMsTraceGenerator(site, period, seed=s)` samples synthetic sessions from a 30-component GMM
  fitted to ACN-Data, together with the empirical daily counts and station usage.

The default periods are Summer 2019 (May 1 – Aug 31), Fall 2019, Spring 2020 and Summer 2021.

`env.reset(seed=s)` reseeds the generator (and `gmm.random_state` for GMM traces), and reruns give
byte-identical metrics. Our runner builds a fresh env for each (policy, day). For each day it
hashes the sessions (arrival, actual and estimated departure, requested kWh, station), the MOER
array and the price arrays, and checks that the hash is the same for every policy. Session IDs are
random `uuid4` values that don't affect anything, so they're left out of the hash.

## Quirks

1. **Day offset in real replay.** `get_event_queue()` builds sessions from `self.day` and then
   advances the day before `reset()` loads MOER and sets the simulator clock. So sessions come from
   day D, while MOER and the clock come from day D+1. Our prices are keyed to the session day D,
   and our outputs record both days (`session_day`, `moer_sim_day`).
2. **Timezone.** `to_la_dt` gives a UTC−07:53 offset, the usual pytz bug from
   `replace(tzinfo=...)`. Our price code converts timestamps with `America/Los_Angeles` and indexes
   by session date, so this doesn't affect it.
3. **Unmet energy isn't reported.** Episodes end after the last departure, and the env never
   reports unmet energy. We compute it from the EV objects (`requested_energy − energy_delivered`).

## Solvers

MOSEK is used for the projection (every step, every policy) and for MPC. SustainGym's `solve_mosek`
only falls back to ECOS on `cp.SolverError`. A missing license raises `mosek.Error`, and ECOS doesn't
ship with cvxpy 1.7.5, so without a license the env crashes. `evcharge/compat.py` replaces that
function. It makes the same MOSEK call (`warm_start=True`), counts solver statuses, and raises an
error instead of dropping into `pdb`.

`--solver CLARABEL` works without a license. Greedy results are identical to MOSEK. SustainGym's
MPC differs slightly (up to 1.2 kWh/day) because its LP has many optimal solutions; see
`mpc_compatibility.md`.
