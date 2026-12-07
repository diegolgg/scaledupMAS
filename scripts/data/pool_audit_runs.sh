#!/bin/bash
# Pool the audit's runs by design and model, so that findings.py (which pools by experiment folder) reads the loop runs
# and the grid runs of one design as one arm. Every run used audit-v1-x8, 256-token messages, 250 actions and steps,
# and medium effort; the loop runs differ from the grid runs only in their folder name.
#
#   scripts/data/pool_audit_runs.sh RUNS_ROOT POOL_DIR
#   PYTHONPATH=src .venv/bin/python scripts/analysis/findings.py POOL_DIR/* --within claim_kind --out OUT
#
# RUNS_ROOT is runs/ of the main checkout, or hub/runs of the downloaded dataset. POOL_DIR gets one folder per arm,
# holding links to run directories, and is rebuilt from scratch.
set -eu
ROOT=$(cd "$1" && pwd); POOL=$2
rm -rf "$POOL"; mkdir -p "$POOL"
link() {  # link ARM SOURCE_EXPERIMENT...: every run directory of the sources into POOL/ARM
  local arm=$1; shift
  mkdir -p "$POOL/$arm"
  for e in "$@"; do
    for r in "$ROOT/$e"/audit_*/; do
      [ -f "$r/eval.json" ] && ln -sfn "${r%/}" "$POOL/$arm/"
    done
  done
  return 0
}
link qwen_sd loop4sd_qwen27 loop5sd_qwen27 loop6sd_qwen27 loop7sd_qwen27 loop8sd_qwen27 grid_sd_qwen27
link qwen_d loop4d_qwen27 loop5d_qwen27 loop6d_qwen27 loop7d_qwen27 grid_d_qwen27
link qwen_off loop6off_qwen27 grid_off_qwen27
link qwen_sd4 grid_sd4_qwen27
link qwen_sd16 grid_sd16_qwen27
link qwen_sd_512tok grid_sd512_qwen27
link qwen_sd32 grid_sd32_qwen27
link qwen_topics grid_topics_qwen27
link qwen_sd_alpha0 grid_sd_alpha0_qwen27
link qwen_sd_placebo grid_sd_placebo_qwen27
link qwen_sd_gamma09 grid_sd_gamma09_qwen27
link qwen_sd_gamma10 grid_sd_gamma10_qwen27
link opus_sd_alpha0 grid_sd_alpha0_opus
link sonnet_sd loop8sd_sonnet grid_sd_sonnet
link hydrogen_sd loop9sd_hydrogen grid_sd_hydrogen
link opus_sd grid_sd_opus
link haiku_sd grid_sd_haiku
for a in "$POOL"/*/; do echo "$(basename "$a"): $(ls "$a" | wc -l | tr -d ' ') runs"; done
