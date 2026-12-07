#!/bin/bash
# A Claude model in the audit grid: sharded with digests (S=8), the paper's regime, medium effort, store on.
#
#   scripts/launch/grid_claude.sh MODEL NAME N SEED CAP
#
# MODEL is the API id (claude-haiku-5-5, claude-sonnet-5, claude-opus-5-5) and NAME the short name in the experiment,
# runs/grid_sd_<NAME>. A spend guard stops the run above CAP dollars at the model's list prices (cached reads at a
# tenth; Opus 5.5's are a twentieth, so its estimate runs slightly high); a stopped run continues with the same scalemas command plus --resume, which replays recorded calls for free.
# EXTRA adds run options (e.g. '--alpha 0') and EXP renames the experiment, as for grid.sh.
set -u
cd "$(dirname "$0")/../.."
MODEL=$1; NAME=$2; N=$3; SEED=$4; CAP=$5; E=${EXP:-grid_sd_$NAME}
case $MODEL in
  *haiku*) PIN=0.1; POUT=0.5 ;;   # Haiku 5.5 (prompts up to 100K tokens)
  *sonnet*) PIN=2; POUT=10 ;;    # Sonnet 5
  *opus*) PIN=4; POUT=20 ;;      # Opus 5.5
  *) echo "unknown model $MODEL" >&2; exit 2 ;;
esac
set -a; . ./.env; set +a
LOG=runs/${E}_N${N}_s${SEED}
.venv/bin/scalemas run --benchmark audit --audit-dir data/audit/frozen/audit-v1-x8 --audit-shards 8 --audit-digest-hint \
  --n "$N" --mode shared --seeds "$SEED" --max-actions 250 --max-steps 250 --max-message-tokens 256 --runs-root runs \
  --provider anthropic --model "$MODEL" --effort medium ${EXTRA:-} --experiment $E > $LOG.log 2>&1 &
RUN=$!
while kill -0 $RUN 2>/dev/null; do
  sleep 60
  COST=$(.venv/bin/python - "$E" "$N" "$SEED" "$PIN" "$POUT" <<'PY'
import glob, json, sys
e, n, s, pin, pout = sys.argv[1:]
pin, pout = float(pin) * 1e-6, float(pout) * 1e-6
i = c = o = 0
for f in glob.glob(f"runs/{e}/*_N{n}_*_s{s}/outputs.jsonl"):
    for line in open(f):
        u = (json.loads(line).get("usage") or {})
        i += u.get("input_tokens", 0); c += u.get("cached_input_tokens", 0); o += u.get("output_tokens", 0)
print(round((i - c) * pin + c * pin / 10 + o * pout, 2))
PY
)
  echo "$(date +%H:%M) estimated \$$COST at list prices (cap \$$CAP)" >> $LOG.spend.log
  if .venv/bin/python -c "import sys; sys.exit(0 if float('$COST') > $CAP else 1)"; then
    kill $RUN; echo "stopped at estimated \$$COST" >> $LOG.spend.log
  fi
done
wait $RUN; STATUS=$?
for R in runs/$E/*_N${N}_*_s${SEED}/; do
  [ -f "$R/eval.json" ] && .venv/bin/python -m analysis.report "$R" > "$R/report.txt" 2>&1
done
echo "$(date '+%a %H:%M') $E N=$N seed=$SEED exit=$STATUS" >> runs/grid_done.log
