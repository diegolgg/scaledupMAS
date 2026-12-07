#!/bin/bash
# Frontier models on Silo-Bench beside the Qwen3.8-27B runs: the six labelled cases, shared store, the
# official sizes, Silo-Bench's default message length (1,024 tokens, as the Qwen runs), with a spend cap for the whole
# set. Jobs run JOBS at a time.
#
#   scripts/launch/silo_frontier.sh MODEL CAP
#
# MODEL is opus (claude-opus-5-5, effort medium, experiment silo_opus_medium) or hydrogen (gemini-4-hydrogen, medium
# thinking, silo_hydrogen_medium). CAP is dollars for the whole set, at list prices for Opus 5.5 ($4 input, $0.20 cached, $20 output) and the
# listed $1.50/$0.15/$7.50 for Hydrogen. Before each job the set's spend so far is checked, and a guard stops every
# run of the set once it passes CAP. --resume skips finished runs and continues stopped ones.
set -u
cd "$(dirname "$0")/../.."
MODEL=$1; CAP=$2; JOBS=${JOBS:-4}
CASES=${CASES:-I-01 I-03 II-11 II-17 III-21 III-23}
PLAN=${PLAN:-"20:0 50:0 50:1 50:2 100:0 100:1 100:2"}  # N:seed
case $MODEL in
  opus) E=silo_opus_medium; P=(--provider anthropic --model claude-opus-5-5 --effort medium); PRICES="4 0.2 20 0" ;;
  hydrogen) E=silo_hydrogen_medium; P=(--provider gemini --model gemini-4-hydrogen --reasoning-effort medium); PRICES="1.5 0.15 7.5 7.5" ;;
  *) echo "MODEL must be opus or hydrogen" >&2; exit 2 ;;
esac
set -a; . ./.env; set +a
export GOOGLE_CLOUD_PROJECT="${GOOGLE_CLOUD_PROJECT:?set GOOGLE_CLOUD_PROJECT to your Vertex AI project}" GOOGLE_CLOUD_LOCATION=global
mkdir -p runs/$E
SPEND=runs/$E.spend.log

cost() {  # the set's spend so far: input, cached input, output, and thinking where billed apart
  .venv/bin/python - "$E" $PRICES <<'PY'
import glob, json, sys
e, pin, pc, pout, pthink = sys.argv[1], *map(float, sys.argv[2:])
i = c = o = r = 0
for f in glob.glob(f"runs/{e}/*/outputs.jsonl"):
    for line in open(f):
        u = json.loads(line).get("usage") or {}
        i += u.get("input_tokens", 0); c += u.get("cached_input_tokens", 0)
        o += u.get("output_tokens", 0); r += u.get("reasoning_tokens", 0)
print(round(((i - c) * pin + c * pc + o * pout + r * pthink) / 1e6, 2))
PY
}

# The guard: every minute, log the spend and stop the whole set above the cap.
(
  while true; do
    sleep 60
    C=$(cost); echo "$(date +%H:%M) estimated \$$C (cap \$$CAP)" >> "$SPEND"
    if .venv/bin/python -c "import sys; sys.exit(0 if float('$C') > $CAP else 1)"; then
      echo "stopped at estimated \$$C" >> "$SPEND"; touch runs/$E.STOP
      pkill -f -- "--experiment $E" ; exit 0
    fi
    [ -f runs/$E.DONE ] && exit 0
  done
) &
GUARD=$!
rm -f runs/$E.STOP runs/$E.DONE

job() {  # job CASE N SEED
  [ -f runs/$E.STOP ] && return 0
  .venv/bin/python -m swarm.cli run --benchmark silo --case "$1" --n "$2" --mode shared --seeds "$3" \
    --silo-data-dir data/silo_bench --max-steps 100 --max-concurrency 64 --runs-root runs --verify-replay --resume \
    "${P[@]}" --experiment "$E" > "runs/$E/${1}_N${2}_s${3}.log" 2>&1
  echo "$(date '+%a %H:%M') $E $1 N=$2 seed=$3 exit=$?" >> runs/silo_frontier_done.log
}
for nm in $PLAN; do
  for c in $CASES; do
    # macOS's bash 3.2 has no `wait -n`: wait until fewer than JOBS jobs run (the guard is one more job).
    while [ "$(jobs -rp | wc -l)" -gt "$JOBS" ]; do sleep 5; done
    job "$c" "${nm%%:*}" "${nm##*:}" &
  done
done
wait
touch runs/$E.DONE; wait $GUARD 2>/dev/null
echo "$(date '+%a %H:%M') $E set finished at estimated \$$(cost)" >> runs/silo_frontier_done.log
