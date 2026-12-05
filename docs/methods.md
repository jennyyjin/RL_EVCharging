# Methods

How the pipeline is built and why. This is the source for the paper's methods and experimental
setup. Numbers are in [`results.md`](results.md).

## 1. Prices

We use CAISO OASIS locational marginal prices at `DLAP_SCE-APND`, the SCE default load aggregation
point (Caltech is in SCE territory). We pull two markets: the hourly day-ahead market (`PRC_LMP`
v12) and the 5-minute real-time market (`PRC_INTVL_LMP` v3). `scripts/fetch_caiso_prices.py`
downloads them and writes `data/caiso/caiso_DLAP_SCE-APND_2026-04-28_2026-08-30.csv`, plus a JSON
file with completeness checks (125 days, 3,000 day-ahead hours, 36,000 real-time intervals, no gaps
or duplicates). Prices are converted from $/MWh to $/kWh. Negative prices are kept.

**Year mapping.** OASIS only keeps about three years of data, so 2019 (the year of the ACN-Data
sessions) is no longer available. We checked 2019, 2021 and 2023, and all return "No data
returned". Instead, each 2019 session day D is paired with price day D + 2555 days, which is
exactly 365 weeks later. May–August 2019 maps to April 29 – August 29, 2026, and weekdays line up
with weekdays. Holidays don't line up (July 4, 2019 maps to July 2, 2026). Since sessions and
prices are both exogenous inputs, this keeps realistic price dynamics. What we lose is the weak
link between a day's weather and its EV usage. 2026 prices also have a deeper midday solar dip
than 2019 prices did.

**What policies pay vs. what they see.** `CAISOPrice` in `evcharge/prices.py` keeps these
separate:

| quantity | definition | used by |
|---|---|---|
| settlement price | real-time 5-min LMP of the interval | reward only |
| `price` (at step t) | real-time LMP of the last completed interval (t−1) | policies |
| `prices_ahead` (12 h) | day-ahead LMP of each future hour, if published by time t | policies |

CAISO publishes day-ahead results for day D around 13:00 on day D−1. To be safe, we treat them as
public from 14:00. Before 14:00, the forecast for hours after midnight falls back to today's
day-ahead price at the same hour. A unit test changes tomorrow's day-ahead prices and checks that
no forecast made before 14:00 moves.

Over all 125 days, the real-time price averages $0.033/kWh (median $0.030). 14% of intervals are
negative. Hourly means are lowest from 07:00 to 12:00 (about $0.015/kWh) and highest at 19:00
(about $0.055/kWh). The day-ahead forecast is off from the hourly real-time price by $0.010/kWh on
average (correlation 0.62).

This matters for the results. Caltech drivers mostly arrive between 08:00 and 10:00, which is
already the cheapest part of the day. Energy cost is also small next to the unmet-energy penalty.
Both limit how much any scheduler can save.

We keep the SCE TOU EV-4 tariff from Lee et al. (2021) as a second price setting. Since it is a
fixed tariff, the settlement price, observed price and forecast are all just the tariff.

## 2. Data splits

| split | days | seeds | used for |
|---|---|---|---|
| train | May 1 – Jun 30, 2019 (61) | 0–60 | PPO training, departure model |
| val | Jul 1–31, 2019 (31) | 61–91 | PPO checkpoint selection, robust-MPC margin |
| test | Aug 1–31, 2019 (31) | 92–122 | final comparison |

The splits are whole months, so correlated days (same drivers, weather and prices) stay in one
split. Test days are never used for training or tuning. The only information that crosses a
boundary is the day-ahead forecast published at 14:00 on a split's last day, which covers the
next split's first day. It is never used for settlement, so the effect is negligible. Splits are
defined in `evcharge/splits.py`.

## 3. Policies

Every online policy sees the same things: remaining demand, the driver's estimated departure, the
observed price and the price forecast. The two new policies also use things an operator has: the
session's arrival time (`mpc_stoch`) and the metered current of the last interval (rampdown). None
of them sees actual departures, future arrivals or future real-time prices. All actions go
through the same projection and feasible rounding.

| name | description |
|---|---|
| `greedy` | SustainGym greedy: max pilot to every EV with demand |
| `llf` | ACN-Sim least-laxity-first, the implementation Lee et al. compare against |
| `mpc` | SustainGym MPC (profit − carbon). Kept as a reference; it optimizes the wrong objective for our task |
| `mpc_cost` | CostMPC: 12 h receding horizon, minimizes forecast energy cost + λ × projected unmet energy (ASA-PM style) |
| `mpc_robust` | CostMPC planning against (estimated departure − margin) |
| `greedy_rd` | greedy with the rampdown cap for tapering batteries |
| `mpc_stoch` | stochastic MPC: CostMPC that weights each planned kWh by the chance the EV is still there, plus rampdown |
| `mpc_stoch_nord` | `mpc_stoch` without rampdown (ablation) |
| `ppo` | MaskablePPO with a parameter-shared per-charger policy (Section 4) |
| `oracle` | Perfect-foresight schedule. Not online: it uses actual departures and realized prices |

### Robust MPC

CostMPC loses energy on drivers who leave before their estimate. In May 2019, 19.7% of drivers
left more than 15 minutes early. The 80th, 90th and 95th percentiles of how early they left are
15, 80 and 165 minutes. Robust MPC plans as if each driver leaves `margin` minutes before their
estimate. We tried margins of 30, 60 and 120 minutes, with 0 (plain CostMPC) as a fourth option,
and picked the one with the lowest mean total cost on validation. `scripts/run_baselines.sh` does
this automatically and writes `results/eval/selected_margin.txt`. That margin is then used as is
on test and in the penalty sweep.

120 minutes won. Validation cost was $61.93/day at 0, $60.81 at 30, $60.21 at 60 and $60.02 at
120. Cost kept falling as the margin grew, and the winner was the largest option, so an even
larger margin might do a little better. As the margin grows, robust MPC behaves more and more like
greedy, which charges every EV as if it were about to leave.

### Rampdown

SustainGym's battery model charges at the pilot until 80% charge, then its maximum rate falls
toward zero as it fills. Near the end of a session an EV can draw a few amps on a 32 A pilot, and
the network limits are applied to pilots, not to what's drawn. Under greedy, about 36 kWh/day of
pilot on the test days goes unused this way, and the network is congested in 27% of steps, so
other EVs get cut while that capacity is wasted.

Lee et al.'s ASA handles this with a rampdown step (Sec. V-E), and nothing in our comparison had
one. Ours is simple: if an EV drew more than 1 A below its pilot in the last interval, its pilot
is capped at the smallest allowed pilot at or above (measured current + 1 A) for the rest of the
session. Taper only lowers the draw, so the cap never holds an EV back. It only needs the
measured current of the last interval, which an ACN meters anyway. `greedy_rd` is greedy with
this cap, and `mpc_stoch` uses it too (`Rampdown` in `evcharge/policies.py`).

### Stochastic MPC

Driver estimates are poor. On the training days the actual stay correlates only 0.32 with the
estimated stay. The median driver leaves 50 minutes after their estimate, but 10% leave more than
2.5 hours early. CostMPC treats the estimate as exact, so it defers charging it never gets to do.
Robust MPC shifts every deadline by the same margin, which is too cautious for late drivers and
not cautious enough for early ones.

The stochastic MPC uses the distribution instead. `evcharge/departures.py` fits the empirical
distribution of (actual − estimated departure) on the 61 training days (1,487 sessions), split
into 5 bins by estimated stay, since short and long estimated stays behave differently. For an EV
still plugged in at step t, it gives

S_i(τ) = P(EV i is still plugged in during interval t + τ | it is plugged in at t),

computed from the training sessions in its bin that lasted past t. If fewer than 30 of them did,
we pool the bins, and if that's still too few we assume the remaining stay is geometric with a
mean of 1 hour.

Since a plan never delivers more than the remaining demand, expected unmet energy is linear in
the plan:

E[unmet_i] = d_i − Σ_τ S_i(τ) e_i,τ.

So the expected-cost problem is the same convex program as CostMPC, with the hard deadline
replaced by these weights. Charging EV i in interval τ is worth λ·S_i(τ) minus the forecast price.
This does two things at once. When the network is congested, EVs likely to leave soon get
capacity first. And charging is deferred to a cheaper hour only when the expected penalty is
smaller than the saving. Charging is allowed wherever S_i(τ) > 0, so EVs that stay past their
estimate keep charging. Everything else (12 h horizon, tie-break terms, network constraints) is
as in CostMPC.

The model uses each session's arrival time and estimated departure, which the operator knows,
and nothing about the actual departure. Its settings (5 bins, the fallbacks, the 1 A rampdown
slack) were fixed before any run and never tuned. Validation was only used as a check that it
works before running test.

### Oracle and lower bound

`evcharge/oracle.py` solves one convex problem for the whole day, using actual arrivals and
departures and realized real-time prices. It minimizes energy cost + λ × unmet energy. As in the
simulator, network limits apply to station pilots, and each EV's current is at most its pilot. It
relaxes two things: rates are continuous (no discrete pilots or minimum pilot), and there is no
battery taper.

Any trajectory the simulator can produce under feasible rounding is feasible for this problem, so
its optimal value is a lower bound on the total cost of any policy that day. We checked every day
of every run against it. None goes below it, and the closest is $0.005/day above.

The `oracle` policy also plays this plan through the simulator. Because of rounding and battery
taper, that realized cost can be worse than greedy's on some days. On validation it is even
worse than the stochastic MPC, since its plan assumes no taper. The bound, not the realized
oracle, is the real reference, which is why we report the share of the gap to it.

## 4. PPO

Code is in `evcharge/rl.py` and `scripts/train_ppo.py`.

### MDP

Each episode is one training day, sampled uniformly from the 61 training days, with 288 five-minute
steps. The observation has 233 numbers, all computed from the env's observation:

- **Per charger:** whether it is active, remaining demand, estimated time left, and laxity.
- **Global:** time of day (sin, cos and fraction), the last real-time price, 12 hourly averages of
  the day-ahead forecast, and the share of active chargers.

The action is a rate level for each charger, from {0, 8, 16, 24, 32} A (MultiDiscrete [5] × 54).
The env then projects onto the network limits and applies feasible rounding, like it does for
every other policy. Idle chargers are masked to 0 with sb3-contrib's `MaskablePPO`. Otherwise the
30–50 idle chargers would add noise to every gradient.

The reward is −(energy cost + λ × unmet kWh at departure), scaled by 0.1, which is exactly the
evaluation metric. We use γ = 1 because episodes have a fixed length. With γ < 1, the departure
penalty (which can come hours after the charging decision) would be discounted relative to energy
cost, so PPO would effectively be optimizing a smaller λ.

### Architecture

The default policy (`SharedStationPolicy`) shares parameters across chargers. The actor is a
2-layer MLP with 64 units. It scores each charger from that charger's 4 features plus the 17
global features, and outputs 5 logits. Every charger uses the same weights, so the policy is
permutation-equivariant (there is a unit test for this). The critic embeds each charger the same
way, takes the mean and max over active chargers, and adds the global features.

We started with a flat MLP over the full 233-number observation. It has to learn each of the 54
chargers separately from a single reward, and it got worse with training. Validation cost rose
from $59.56/day at initialization to $65.34/day after 150k steps, and unmet energy in training
episodes went from 70 to 95 kWh/day. That run is kept in `results/ppo/ablation_mlp_caiso_lam1_seed0/`.
With parameter sharing, every active charger at every step is a training sample for the same small
network.

### Initialization

The output bias for the 32 A level starts at +2. With near-zero initial weights, each charger then
picks 32 A with probability 0.65, and the deterministic (argmax) policy is exactly greedy. So
training starts from a safe policy and has to learn when to deviate from it, instead of starting
from random rates that leave most EVs undercharged. Because the untrained policy is greedy, we
evaluate it once as a reference (`checkpoint = init`), but it can never be the selected model.

### Training and selection

We use 6 parallel envs with 1,152 steps each per update (4 days). Other settings: minibatch 1,152,
10 epochs, learning rate 1e-4, GAE λ 0.95, clip 0.2, no entropy bonus, 1.5M steps in total. Every
150k steps, the deterministic policy runs on all 31 validation days, and we keep the checkpoint
with the lowest mean cost (`best_checkpoint.json` records which one). Test numbers come from
`run_experiment.py --policies ppo`, with the same runner, checks and metrics as every other
policy. `PPOPolicy` refuses to run if the price model, penalty, forecast length or rounding differ
from training, or if the checkpoint is untrained.

### Runs

All runs use seed 0 and CAISO prices. Validation curves are in `figures/ppo_learning`.

| run | λ | init bias | lr | steps | envs × steps/update | selected checkpoint (val $/day) |
|---|---|---|---|---|---|---|
| `shared_caiso_lam1_seed0` | 1 | 2 | 1e-4 | 1.5M | 6 × 1152 | 150k (59.56, same as greedy) |
| `shared_caiso_lam0.1_seed0` | 0.1 | 2 | 1e-4 | 0.9M | 4 × 1728 | 150k (15.29, same as greedy) |
| `shared_caiso_lam0.1_nobias_seed0` | 0.1 | 0 | 3e-4 | 0.9M | 4 × 1728 | 905k (16.09) |
| `ablation_mlp_caiso_lam1_seed0` | 1 | 2 | 3e-4 | 150k (stopped) | 6 × 576 | none (65.34, worse than init) |

The MLP run used an earlier version of the code with γ = 0.995 and a 256×256 network. It was
originally saved as `results/ppo/caiso_lam1_seed0`, and we only keep it to justify the
architecture.

At λ = 1, every validation checkpoint matched greedy to the cent, so the first eligible one
(150k) was kept. We added λ = 0.1 because energy cost matters more there, which should leave more
room to beat greedy. We trained two configurations at λ = 0.1 and report the greedy-initialized
one, since it had the lower validation cost. The no-bias run is shown on test only as an ablation.
Both λ = 0.1 runs use the same number of samples per update as the λ = 1 run (6,912).

We only trained one seed per configuration, because each run took about 5 hours on a laptop. For
the greedy-initialized runs this doesn't matter much, since their policy never changed from
greedy. For the no-bias run, seed variance is unknown.

## 5. Metrics

- **Total cost** = energy cost + λ × unmet energy, in $/day. This is the objective. λ = $1/kWh in
  the main setting.
- **Avoidable unmet energy** leaves out energy that no policy could have delivered. For each EV, we
  subtract max(0, requested − stay × 32 A × 0.017333 kWh/(A·period)) from its unmet energy. On
  validation, about 45 kWh/day of greedy's unmet energy is unavoidable, so raw totals hide most
  of the differences between policies.
- **Gap closed** = (greedy − policy) / (greedy − lower bound), on total cost over the same days. 0
  is greedy and 1 is the bound.
- **Paired differences vs. greedy** use the same days: mean ± standard error, plus how many days
  the policy was lower. Figures show 95% confidence intervals over days.
- **PPO seeds** are evaluated separately. With several seeds, the tables show mean ± sd across
  seeds. Here each configuration has one.

## 6. Reproducing

```bash
.venv/bin/python scripts/fetch_caiso_prices.py --start 2026-04-28 --end 2026-08-30   # data, ~3 min
.venv/bin/python -m pytest -q tests                                                  # 14 tests
scripts/run_baselines.sh 4                                       # all non-RL runs incl. stochastic MPC, ~3.5 h
RUN=".venv/bin/python scripts/run_experiment.py --env cost --price caiso --solver CLARABEL --workers 4"
TRAIN=".venv/bin/python scripts/train_ppo.py --arch shared --price caiso --eval-every 150000 --seed 0 --solver CLARABEL"

# PPO, lambda = 1 (main setting)
$TRAIN --unmet-penalty 1.0 --timesteps 1500000 --n-envs 6 --n-steps 1152 --batch-size 1152 --lr 1e-4 \
    --out results/ppo/shared_caiso_lam1_seed0
$RUN --split test --policies ppo --ppo-model results/ppo/shared_caiso_lam1_seed0 --out results/eval/caiso_test_ppo_lam1_seed0

# PPO, lambda = 0.1: two configurations, chosen on validation
$TRAIN --unmet-penalty 0.1 --timesteps 900000 --n-envs 4 --n-steps 1728 --batch-size 1152 --lr 1e-4 \
    --greedy-init-bias 2.0 --out results/ppo/shared_caiso_lam0.1_seed0
$TRAIN --unmet-penalty 0.1 --timesteps 900000 --n-envs 4 --n-steps 1728 --batch-size 1152 --lr 3e-4 \
    --greedy-init-bias 0.0 --out results/ppo/shared_caiso_lam0.1_nobias_seed0
for R in seed0 nobias_seed0; do
  $RUN --split test --unmet-penalty 0.1 --policies ppo --ppo-model results/ppo/shared_caiso_lam0.1_$R \
      --out results/eval/caiso_test_lam0.1_ppo_$R
done

# validation references at lambda = 0.1 (for the learning-curve figure)
$RUN --split val --unmet-penalty 0.1 --policies greedy mpc_cost oracle --out results/eval/caiso_val_lam0.1_base
$RUN --split val --unmet-penalty 0.1 --policies mpc_robust --departure-margin-min 120 \
    --out results/eval/caiso_val_lam0.1_robust120

# figures
.venv/bin/python scripts/make_figures.py \
  --test results/eval/caiso_test results/eval/caiso_test_ppo_lam1_seed0 results/eval/caiso_test_stoch \
  --sweep results/eval/caiso_test results/eval/caiso_test_lam0.1 results/eval/caiso_test_lam0.25 \
          results/eval/caiso_test_lam0.5 results/eval/caiso_test_ppo_lam1_seed0 results/eval/caiso_test_lam0.1_ppo_seed0 \
          results/eval/caiso_test_stoch results/eval/caiso_test_lam0.1_stoch results/eval/caiso_test_lam0.25_stoch \
          results/eval/caiso_test_lam0.5_stoch \
  --ppo-runs results/ppo/shared_caiso_lam1_seed0 results/ppo/shared_caiso_lam0.1_seed0 \
             results/ppo/shared_caiso_lam0.1_nobias_seed0 \
  --val results/eval/caiso_val_base results/eval/caiso_val_robust120 results/eval/caiso_val_lam0.1_base \
        results/eval/caiso_val_lam0.1_robust120 \
  --out figures
```

To rebuild the tables in `docs/results.md`, run the commands below, then paste the "Key findings"
section back in at the top.

```bash
MT=".venv/bin/python scripts/make_tables.py"; E=results/eval; {
$MT --merge --title "Main result: test days (Aug 2019), CAISO, λ = \$1/kWh" $E/caiso_test $E/caiso_test_ppo_lam1_seed0 $E/caiso_test_stoch
$MT --no-header --merge --title "Test days, CAISO, λ = \$0.5/kWh" $E/caiso_test_lam0.5 $E/caiso_test_lam0.5_stoch
$MT --no-header --merge --title "Test days, CAISO, λ = \$0.25/kWh" $E/caiso_test_lam0.25 $E/caiso_test_lam0.25_stoch
$MT --no-header --merge --title "Test days, CAISO, λ = \$0.1/kWh (PPO: selected greedy-initialised model, plus the no-initial-bias ablation)" \
    $E/caiso_test_lam0.1 $E/caiso_test_lam0.1_ppo_seed0 $E/caiso_test_lam0.1_ppo_nobias_seed0 $E/caiso_test_lam0.1_stoch
$MT --no-header --merge --title "Test days, TOU tariff (secondary price setting), λ = \$1/kWh" $E/tou_test $E/tou_test_stoch
$MT --no-header --merge --title "Validation days (Jul 2019), CAISO, λ = \$1/kWh: robust-MPC margin selection" \
    $E/caiso_val_base $E/caiso_val_robust30 $E/caiso_val_robust60 $E/caiso_val_robust120
$MT --no-header --merge --title "Validation days (Jul 2019), CAISO, λ = \$1/kWh: rampdown and stochastic MPC (check only, nothing tuned)" $E/caiso_val_stoch
$MT --no-header --merge --title "Validation days (Jul 2019), CAISO, λ = \$0.1/kWh" $E/caiso_val_lam0.1_base $E/caiso_val_lam0.1_robust120
$MT --no-header --merge --title "Validation days (Jul 2019), CAISO, λ = \$0.1/kWh: rampdown and stochastic MPC" $E/caiso_val_lam0.1_stoch
$MT --no-header results/cost_tou_real_caltech_may2019 results/sustaingym_default_real_caltech_may2019_wk1 \
    results/sustaingym_default_gmm_caltech_summer2019
} > docs/results.md
```
