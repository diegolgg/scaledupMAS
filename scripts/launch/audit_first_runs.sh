#!/bin/bash
# The audit's first runs, made before the grid had its own experiment names. Each is the grid's design under an
# older name, and scripts/data/pool_audit_runs.sh pools it into the same arm as the grid runs of that design.
# This script re-creates one of them by calling the grid launchers with the original experiment name.
#
#   scripts/launch/audit_first_runs.sh EXPERIMENT [PORT]
#
# PORT is the local port of the vLLM server for Qwen3.8-27B (scripts/launch/serve_vllm.sh); the Claude and Gemini
# runs read their credentials from .env, as grid_claude.sh and grid_hydrogen.sh do.
#
#   EXPERIMENT          design and size                              equivalent call
#   loop4d_qwen27       unsharded, N = 64, seed 0                    grid.sh PORT d 64 0 250 loop4d_qwen27
#   loop4sd_qwen27      sharded S = 8, N = 64, seed 0                grid.sh PORT sd 64 0 250 loop4sd_qwen27
#   loop5d_qwen27       unsharded, N = 64, seed 1                    grid.sh PORT d 64 1 250 loop5d_qwen27
#   loop5sd_qwen27      sharded, N = 64, seed 1                      grid.sh PORT sd 64 1 250 loop5sd_qwen27
#   loop6d_qwen27       unsharded, N = 64, seed 2                    grid.sh PORT d 64 2 250 loop6d_qwen27
#   loop6sd_qwen27      sharded, N = 64, seed 2                      grid.sh PORT sd 64 2 250 loop6sd_qwen27
#   loop6off_qwen27     no store, N = 64, seed 0                     grid.sh PORT off 64 0 250 loop6off_qwen27
#   loop7d_qwen27       unsharded, N = 64, seed 3                    grid.sh PORT d 64 3 250 loop7d_qwen27
#   loop7sd_qwen27      sharded, N = 64, seed 3                      grid.sh PORT sd 64 3 250 loop7sd_qwen27
#   loop8sd_qwen27      sharded, N = 32, seed 0                      grid.sh PORT sd 32 0 250 loop8sd_qwen27
#   loop8sd_sonnet      Claude Sonnet 5, sharded, N = 32, seed 0     EXP=loop8sd_sonnet grid_claude.sh claude-sonnet-5 sonnet 32 0 CAP
#   loop9sd_hydrogen    Gemini 4 Hydrogen, sharded, N = 32, seed 0   EXP=loop9sd_hydrogen grid_hydrogen.sh 32 0 CAP
set -u
here="$(dirname "$0")"
E=${1:?usage: audit_first_runs.sh EXPERIMENT [PORT]}; PORT=${2:-}
CAP=${CAP:-150}
qwen() { "$here/grid.sh" "${PORT:?the Qwen runs need PORT}" "$1" "$2" "$3" 250 "$E"; }
case $E in
  loop4d_qwen27) qwen d 64 0 ;;     loop4sd_qwen27) qwen sd 64 0 ;;
  loop5d_qwen27) qwen d 64 1 ;;     loop5sd_qwen27) qwen sd 64 1 ;;
  loop6d_qwen27) qwen d 64 2 ;;     loop6sd_qwen27) qwen sd 64 2 ;;
  loop6off_qwen27) qwen off 64 0 ;;
  loop7d_qwen27) qwen d 64 3 ;;     loop7sd_qwen27) qwen sd 64 3 ;;
  loop8sd_qwen27) qwen sd 32 0 ;;
  loop8sd_sonnet) EXP=$E "$here/grid_claude.sh" claude-sonnet-5 sonnet 32 0 "$CAP" ;;
  loop9sd_hydrogen) EXP=$E "$here/grid_hydrogen.sh" 32 0 "$CAP" ;;
  *) echo "unknown experiment $E (see the table at the top of this script)" >&2; exit 2 ;;
esac
