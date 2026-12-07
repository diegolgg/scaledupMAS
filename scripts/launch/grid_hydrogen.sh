#!/bin/bash
# Gemini 4 Hydrogen in the audit grid: sharded with digests (S=8), the paper's regime, medium thinking, store on.
#
#   scripts/launch/grid_hydrogen.sh N SEED CAP
#
# Writes runs/grid_sd_hydrogen. Runs through Vertex AI, with a spend guard that stops the run above CAP dollars at Hydrogen's listed prices ($1.50 per million input,
# $0.15 cached, which is above the listed $0.075, and $7.50 output and thinking). Gemini reports thinking tokens apart
# from output tokens, so both are counted. A stopped run continues with the same command plus --resume, which replays
# the recorded calls for free.
# EXTRA adds run options (e.g. '--alpha 0') and EXP renames the experiment, as for grid.sh.
set -u
cd "$(dirname "$0")/../.."
N=$1; SEED=$2; CAP=$3; E=${EXP:-grid_sd_hydrogen}
set -a; . ./.env; set +a
export GOOGLE_CLOUD_PROJECT="${GOOGLE_CLOUD_PROJECT:?set GOOGLE_CLOUD_PROJECT to your Vertex AI project}" GOOGLE_CLOUD_LOCATION=global
LOG=runs/${E}_N${N}_s${SEED}
.venv/bin/scalemas run --benchmark audit --audit-dir data/audit/frozen/audit-v1-x8 --audit-shards 8 --audit-digest-hint \
  --n "$N" --mode shared --seeds "$SEED" --max-actions 250 --max-steps 250 --max-message-tokens 256 --runs-root runs \
  --provider gemini --model gemini-4-hydrogen --reasoning-effort medium ${EXTRA:-} --experiment $E > $LOG.log 2>&1 &
RUN=$!
while kill -0 $RUN 2>/dev/null; do
  sleep 60
  COST=$(.venv/bin/python - "$E" "$N" "$SEED" <<'PY'
import glob, json, sys
e, n, s = sys.argv[1:]
i = c = o = 0
for f in glob.glob(f"runs/{e}/*_N{n}_*_s{s}/outputs.jsonl"):
    for line in open(f):
        u = (json.loads(line).get("usage") or {})
        i += u.get("input_tokens", 0); c += u.get("cached_input_tokens", 0)
        o += u.get("output_tokens", 0) + u.get("reasoning_tokens", 0)
print(round((i - c) * 1.5e-6 + c * 0.15e-6 + o * 7.5e-6, 2))
PY
)
  echo "$(date +%H:%M) estimated \$$COST at Hydrogen's listed prices (cap \$$CAP)" >> $LOG.spend.log
  if .venv/bin/python -c "import sys; sys.exit(0 if float('$COST') > $CAP else 1)"; then
    kill $RUN; echo "stopped at estimated \$$COST" >> $LOG.spend.log
  fi
done
wait $RUN; STATUS=$?
for R in runs/$E/*_N${N}_*_s${SEED}/; do
  [ -f "$R/eval.json" ] && .venv/bin/python -m analysis.report "$R" > "$R/report.txt" 2>&1
done
echo "$(date '+%a %H:%M') $E N=$N seed=$SEED exit=$STATUS" >> runs/grid_done.log
