#!/usr/bin/env bash
# Serve an open-weight model with vLLM on a GPU node, one replica per GPU behind one endpoint.
#
#   scripts/launch/serve_vllm.sh HOST MODEL [--gpus 0,1] [--port 8104] [--max-model-len N] [--max-num-seqs 256]
#   scripts/launch/serve_vllm.sh HOST --stop [--port 8104]
#
# HOST is an SSH host (e.g. gpu-node-1) and MODEL one of the presets below. Without --gpus the script takes
# every GPU that holds no memory, and it refuses a GPU in use, so it never shares a GPU with someone else's job.
# The server binds to 127.0.0.1 on the node, so reach it through the tunnel the script prints, then run the swarm
# with --provider vllm --base-url http://127.0.0.1:PORT/v1 --model MODEL.
#
# The venv and logs go to ~/scalemas-vllm and the weights to the default Hugging Face cache. On a node with a small
# home disk, point both at a large one, e.g. ROOT=/scratch/$USER/vllm HF_HOME=/scratch/$USER/hf scripts/launch/serve_vllm.sh ...
# or, where no disk is free, at the node's RAM disk (/dev/shm), which a reboot clears.
set -euo pipefail

usage() { sed -n '2,14p' "$0" | sed -E 's/^# ?//'; exit 2; }
[[ $# -ge 2 ]] || usage
HOST=$1; MODEL=$2; shift 2
GPUS=""; PORT=8104; MAX_LEN=""; MAX_SEQS=256
while [[ $# -gt 0 ]]; do
  case $1 in
    --gpus) GPUS=$2; shift 2 ;;
    --port) PORT=$2; shift 2 ;;
    --max-model-len) MAX_LEN=$2; shift 2 ;;
    --max-num-seqs) MAX_SEQS=$2; shift 2 ;;
    *) usage ;;
  esac
done

if [[ $MODEL == --stop ]]; then
  ssh "$HOST" "tmux kill-session -t vllm_$PORT && echo 'Stopped vllm_$PORT.'"
  exit 0
fi

# Each preset is a Hugging Face repository, the parsers vLLM needs to read the model's tool calls and reasoning, and a
# default context length, under vLLM 0.34.0. Qwen3.5-9B, the paper's open model, takes the flags of its model card, which asks for at least 128K tokens of
# context so that its thinking is not cut short, and it is served without its vision encoder, which no task uses.
# Qwen3.8-27B, the stronger Qwen that the audit's planted conflicts need, has Qwen3.5's architecture and takes its flags.
case $MODEL in
  gpt-oss-120b) REPO=openai/gpt-oss-120b; PARSERS="--tool-call-parser openai --reasoning-parser openai_gptoss"; LEN=65536 ;;
  qwen3.5-9b) REPO=Qwen/Qwen3.5-9B; PARSERS="--tool-call-parser qwen3_coder --reasoning-parser qwen3 --language-model-only"; LEN=131072 ;;
  qwen3.8-27b) REPO=Qwen/Qwen3.8-27B; PARSERS="--tool-call-parser qwen3_coder --reasoning-parser qwen3 --language-model-only"; LEN=131072 ;;
  *) echo "Unknown model '$MODEL'. Presets: gpt-oss-120b, qwen3.5-9b, qwen3.8-27b." >&2; exit 2 ;;
esac
MAX_LEN=${MAX_LEN:-$LEN}

# ssh joins its arguments into one command line, so each is quoted for the remote shell.
ARGS=$(printf ' %q' "$MODEL" "$REPO" "$PORT" "$MAX_LEN" "$MAX_SEQS" "$GPUS" "$PARSERS")
ssh "$HOST" "ROOT=$(printf %q "${ROOT:-}") HF_DIR=$(printf %q "${HF_HOME:-}") bash -s --$ARGS" <<'REMOTE'
set -euo pipefail
NAME=$1; REPO=$2; PORT=$3; MAX_LEN=$4; MAX_SEQS=$5; GPUS=$6; PARSERS=$7
ROOT=${ROOT:-$HOME/scalemas-vllm}
VENV=$ROOT/.venv
VLLM_VERSION=0.34.0
mkdir -p "$ROOT/logs" "$ROOT/tmp"
if [[ -n $HF_DIR ]]; then export HF_HOME=$HF_DIR; fi

if tmux has-session -t "vllm_$PORT" 2>/dev/null; then
  echo "A server already runs in tmux session vllm_$PORT. Stop it with --stop --port $PORT." >&2
  exit 1
fi

# vLLM pinned to the version that served the runs, in a venv of its own, with uv's package cache beside it so
# that a node with a small home disk can put everything on a large one through ROOT.
export PATH=$HOME/.local/bin:$PATH UV_CACHE_DIR=$ROOT/uv-cache UV_PYTHON_INSTALL_DIR=$ROOT/python
if [[ ! -x $VENV/bin/vllm ]]; then
  command -v uv >/dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh
  uv venv --python 3.12 "$VENV"
  uv pip install --python "$VENV/bin/python" "vllm==$VLLM_VERSION"
fi

# Triton compiles small C helpers when the server starts, so it needs a C compiler. Where the node has none, zig's,
# from PyPI, stands in, installed into the venv rather than the system.
COMPILER=""
if [[ -z ${CC:-} ]] && ! command -v cc >/dev/null; then
  "$VENV/bin/python" -c "import ziglang" 2>/dev/null || uv pip install --python "$VENV/bin/python" ziglang
  mkdir -p "$ROOT/bin"
  printf '#!/usr/bin/env bash\nexec %q -m ziglang cc "$@"\n' "$VENV/bin/python" >"$ROOT/bin/cc"
  chmod +x "$ROOT/bin/cc"
  COMPILER="CC=$ROOT/bin/cc"
fi

# The GPUs asked for, each of which must be free, or else every free GPU, where free means it holds under 1 GiB.
FREE=" $(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits | awk -F', ' '$2 < 1024 {printf "%s ", $1}')"
if [[ -z $GPUS ]]; then
  GPUS=$(echo $FREE | tr ' ' ',')
  [[ -n $GPUS ]] || { echo "No free GPU on $(hostname)." >&2; exit 1; }
else
  for g in ${GPUS//,/ }; do
    [[ $FREE == *" $g "* ]] || { echo "GPU $g is in use on $(hostname)." >&2; exit 1; }
  done
fi
REPLICAS=$(awk -F, '{print NF}' <<<"$GPUS")
LOG=$ROOT/logs/${NAME}_$PORT.log

# The weights, fetched before the server starts so that the wait below covers only loading them. Copies of the
# checkpoint in other formats (gpt-oss ships two) are skipped, and the download goes through Hugging Face's plain
# file CDN, since its chunked (xet) one rate-limited a second node's download of the same model within minutes.
HF_HUB_DISABLE_XET=1 "$VENV/bin/python" -c "import sys; from huggingface_hub import snapshot_download; \
snapshot_download(sys.argv[1], ignore_patterns=['original/*', 'metal/*'])" "$REPO" >/dev/null

# One replica per GPU behind one endpoint, since each model here fits on one GPU and replicas scale throughput with
# no communication between GPUs. Prefix caching reuses the prompt every agent shares and each agent's own growing
# conversation, and reporting cached tokens puts the hits in each run's usage. The batch limits leave room for many
# agents' requests at once. The server's temporary files go to ROOT, since vLLM locks a file in the temporary
# directory named after the model, and a lock that another account left in a shared /tmp stops it from starting. Its
# variables are set on its command line, because tmux starts it with the environment of a tmux server that may predate
# this shell, and without them vLLM's own check of the weights would download them again into the home cache.
ENVS="TMPDIR=$ROOT/tmp HF_HUB_DISABLE_XET=1${HF_HOME:+ HF_HOME=$HF_HOME}"
tmux new-session -d -s "vllm_$PORT" "$COMPILER $ENVS CUDA_VISIBLE_DEVICES=$GPUS $VENV/bin/vllm serve $REPO \
  --served-model-name $NAME --host 127.0.0.1 --port $PORT \
  --data-parallel-size $REPLICAS --tensor-parallel-size 1 \
  --gpu-memory-utilization 0.90 --max-model-len $MAX_LEN \
  --max-num-seqs $MAX_SEQS --max-num-batched-tokens 16384 \
  --enable-prefix-caching --enable-prompt-tokens-details \
  --enable-auto-tool-choice $PARSERS \
  --disable-uvicorn-access-log 2>&1 | tee $LOG"
echo "Starting $NAME on $(hostname), GPUs $GPUS, port $PORT, log $LOG."

# Wait until it answers, or say why it stopped. Loading takes minutes, and longer when the weights must be downloaded.
for i in $(seq 1 240); do
  if curl -sf "http://127.0.0.1:$PORT/health" >/dev/null; then
    echo "Ready after about $((i * 5)) s."
    exit 0
  fi
  if ! tmux has-session -t "vllm_$PORT" 2>/dev/null; then
    echo "The server exited:" >&2
    tail -40 "$LOG" >&2
    exit 1
  fi
  sleep 5
done
echo "Not ready after 20 minutes:" >&2
tail -40 "$LOG" >&2
exit 1
REMOTE

echo "Tunnel: ssh -N -L $PORT:127.0.0.1:$PORT $HOST"
echo "Swarm:  --provider vllm --base-url http://127.0.0.1:$PORT/v1 --model $MODEL"
