#!/bin/bash
# Fall 2019 hold-out evaluation of the frozen policies (plan: docs/holdout_plan.md).
# Nothing here is trained or tuned: departure model = May-June 2019, robust margin = 120 min
# (chosen on July), PPO = results/ppo/shared_caiso_lam1_seed0.
# Needs data/caiso/caiso_DLAP_SCE-APND_2026-08-28_2026-12-04.csv:
#   .venv/bin/python scripts/fetch_caiso_prices.py --start 2026-08-28 --end 2026-12-04
# Usage: scripts/run_holdout.sh [workers]
set -euo pipefail
cd "$(dirname "$0")/.."
PY=.venv/bin/python
W=${1:-8}
R=results/holdout
mkdir -p $R
RUN="$PY scripts/run_experiment.py --env cost --solver CLARABEL --workers $W --split holdout"
MARGIN=$(head -1 results/eval/selected_margin.txt)

# 1. main setting
$RUN --price caiso --policies greedy llf mpc mpc_cost mpc_robust greedy_rd mpc_stoch mpc_stoch_nord oracle \
     --departure-margin-min $MARGIN --out $R/caiso
$RUN --price caiso --policies ppo --ppo-model results/ppo/shared_caiso_lam1_seed0 --out $R/caiso_ppo_lam1_seed0

# 2. penalty sweep
for L in 0.5 0.25 0.1; do
  $RUN --price caiso --unmet-penalty $L --policies greedy llf greedy_rd mpc_stoch oracle --out $R/caiso_lam$L
done

# 3. TOU tariff
$RUN --price tou --policies greedy llf mpc_cost greedy_rd mpc_stoch oracle --out $R/tou
echo HOLDOUT_DONE
