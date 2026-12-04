#!/bin/bash
# Milestone 3: every non-RL run behind the reported results, in dependency order.
#   1. validation (July): baselines + robust-MPC margin candidates
#   2. pick the margin with the lowest mean validation total cost (CostMPC = margin 0 competes too)
#   3. test (August), CAISO, lambda = $1/kWh: all baselines + oracle
#   4. test, CAISO, unmet-penalty sweep (cost-service frontier)
#   5. test, TOU tariff (secondary price setting)
# PPO is trained separately (scripts/train_ppo.py) and evaluated on test with run_experiment.py.
# Usage: scripts/run_m3_baselines.sh [workers]      (about 2 h with 4 workers on CLARABEL)
set -euo pipefail
cd "$(dirname "$0")/.."
PY=.venv/bin/python
W=${1:-4}
R=results/m3
mkdir -p $R
RUN="$PY scripts/run_experiment.py --env cost --solver CLARABEL --workers $W"

# 1. validation
$RUN --price caiso --split val --policies greedy llf mpc_cost oracle --out $R/caiso_val_base
for M in 30 60 120; do
  $RUN --price caiso --split val --policies mpc_robust --departure-margin-min $M --out $R/caiso_val_robust$M
done

# 2. margin selection on validation total cost
M=$($PY - <<'EOF'
import pandas as pd
rows = {0: pd.read_csv('results/m3/caiso_val_base/episodes.csv').query("policy == 'mpc_cost'").total_cost_usd.mean()}
for m in (30, 60, 120):
    rows[m] = pd.read_csv(f'results/m3/caiso_val_robust{m}/episodes.csv').total_cost_usd.mean()
best = min(rows, key=rows.get)
with open('results/m3/selected_margin.txt', 'w') as f:
    f.write(f'{best}\n# mean validation total cost $/day by margin (min): {rows}\n')
print(best)
EOF
)
echo "selected robust-MPC margin: $M min"
ROBUST="mpc_robust"; MARGIN="--departure-margin-min $M"
if [ "$M" = "0" ]; then ROBUST=""; MARGIN=""; fi   # margin 0 is CostMPC itself; nothing extra to run

# 3. test, main setting
$RUN --price caiso --split test --policies greedy llf mpc mpc_cost $ROBUST oracle $MARGIN --out $R/caiso_test

# 4. penalty sweep (same days, same margin)
for L in 0.1 0.25 0.5; do
  $RUN --price caiso --split test --unmet-penalty $L --policies greedy llf mpc_cost $ROBUST oracle \
       $MARGIN --out $R/caiso_test_lam$L
done

# 5. TOU tariff
$RUN --price tou --split test --policies greedy llf mpc_cost $ROBUST oracle $MARGIN --out $R/tou_test
echo M3_BASELINES_DONE
