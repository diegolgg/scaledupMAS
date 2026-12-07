#!/usr/bin/env bash
# Run the Silo-Bench sweep for one model: every case at once, and within a case the seeds in turn, so that each seed
# covers every size and condition before the next seed starts.
#
#   scripts/launch/silo_sweep.sh EXPERIMENT BASE_URL MODEL
#
# Run it from the repository root. The settings follow the Silo-Bench
# paper: its sizes, up to 100 rounds, which our runner ends early once every agent has answered, the model's default
# temperature, and at each size its baseline of one agent holding that instance's whole input, with no store. Each run
# is its own process, so a failed run is logged as FAILED and the sweep goes on, and each run is resumed if it was cut
# off and skipped if it finished, so running the same command again fills the gaps. Change the grid through the
# environment:
#
#   CASES (default two per level: I-01,I-03,II-11,II-17,III-21,III-23)   NS (2,5,10,20,50,100)
#   MODES (shared,private,none)   SEEDS (0,1,2)   BASELINE (1, or 0 to skip it)   SILO_DATA (data/silo_bench)
#   EXTRA (more `swarm.cli run` arguments, e.g. "--reasoning-effort medium")
#
# Each case logs to runs/EXPERIMENT/logs/CASE_sSEEDS.log, so sweeps of other seeds can run beside it.
set -euo pipefail
[[ $# -eq 3 ]] || { sed -n '2,18p' "$0" | sed -E 's/^# ?//'; exit 2; }
EXP=$1; URL=$2; MODEL=$3
CASES=${CASES:-I-01,I-03,II-11,II-17,III-21,III-23}
NS=${NS:-2,5,10,20,50,100}
MODES=${MODES:-shared,private,none}
SEEDS=${SEEDS:-0,1,2}
BASELINE=${BASELINE:-1}
DATA=${SILO_DATA:-data/silo_bench}
read -r -a EXTRA_ARGS <<<"${EXTRA:-}"
LOGS=runs/$EXP/logs
mkdir -p "$LOGS"

run() {  # case, N, mode, seed, and optionally --silo-single-agent
  .venv/bin/python -m swarm.cli run --benchmark silo --case "$1" --n "$2" --mode "$3" --seeds "$4" ${5:+"$5"} \
    --silo-data-dir "$DATA" --provider vllm --base-url "$URL" --model "$MODEL" \
    --max-steps 100 --max-concurrency 256 --experiment "$EXP" --runs-root runs --verify-replay --resume ${EXTRA_ARGS[@]+"${EXTRA_ARGS[@]}"} \
    || echo "FAILED: case $1, N=$2, $3, seed $4 ${5:-}"
}

for case in ${CASES//,/ }; do
  (
    for seed in ${SEEDS//,/ }; do
      for n in ${NS//,/ }; do
        for mode in ${MODES//,/ }; do run "$case" "$n" "$mode" "$seed"; done
        if [[ $BASELINE == 1 ]]; then run "$case" "$n" none "$seed" --silo-single-agent; fi
      done
    done
  ) >"$LOGS/${case}_s${SEEDS//,/-}.log" 2>&1 &
done
wait
echo "Sweep $EXP finished; $(cat "$LOGS"/*.log | grep -c '^FAILED' || true) runs failed (grep FAILED $LOGS/*.log)."
