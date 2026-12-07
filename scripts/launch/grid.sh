#!/bin/bash
# The audit grid (docs/data.md, "Designs"): Qwen3.8-27B at medium reasoning in the paper's regime (audit-v1-x8,
# 256-token messages, 250 actions and steps), one run per call, written to runs/grid_<design>_qwen27.
#
#   scripts/launch/grid.sh PORT DESIGN N SEED [ACTIONS] [EXPERIMENT]
#
# DESIGN is sd (store on, S=8 shards, digests), sd4, sd16 or sd32 (the same with S=4, 16 or 32), topics (store on, digests, agents holding one or two of four topic blocks), d (store on, unsharded, digests) or off (store off, unsharded, digest
# prompt). ACTIONS defaults to 250. PORT is the local port of the vLLM server (serve_vllm.sh). Concurrency is N: runs are step-synchronous, so it changes speed only (the runner treats it as
# volatile), and the default of 32 would leave 128 agents waiting on each other's calls. MSG_TOKENS in the environment
# changes the message limit from the paper's 256, and EXTRA adds run options (e.g. '--alpha 0' or '--audit-placebo');
# such a run must also be given its own EXPERIMENT name.
set -u
cd "$(dirname "$0")/../.."
PORT=$1; DESIGN=$2; N=$3; SEED=$4; ACTIONS=${5:-250}; E=${6:-grid_${DESIGN}_qwen27}
case $DESIGN in
  sd) D="--mode shared --audit-shards 8" ;;
  sd4) D="--mode shared --audit-shards 4" ;;
  sd16) D="--mode shared --audit-shards 16" ;;
  sd32) D="--mode shared --audit-shards 32" ;;
  topics) D="--mode shared --audit-topics v1" ;;
  d) D="--mode shared" ;;
  off) D="--mode none" ;;
  *) echo "DESIGN must be sd, sd4, sd16, sd32, topics, d or off" >&2; exit 2 ;;
esac
LOG=runs/${E}_N${N}_s${SEED}.log
.venv/bin/scalemas run --benchmark audit --audit-dir data/audit/frozen/audit-v1-x8 --audit-digest-hint $D \
  --n "$N" --seeds "$SEED" --max-actions "$ACTIONS" --max-steps "$ACTIONS" --max-message-tokens "${MSG_TOKENS:-256}" --runs-root runs \
  --provider vllm --model qwen3.8-27b --base-url "http://localhost:$PORT/v1" --reasoning-effort medium \
  --max-concurrency "$N" ${EXTRA:-} --experiment "$E" > "$LOG" 2>&1
STATUS=$?
for R in runs/$E/*_N${N}_*_s${SEED}/; do
  [ -f "$R/eval.json" ] && .venv/bin/python -m analysis.report "$R" > "$R/report.txt" 2>&1
done
echo "$(date '+%a %H:%M') $E N=$N seed=$SEED exit=$STATUS" >> runs/grid_done.log
