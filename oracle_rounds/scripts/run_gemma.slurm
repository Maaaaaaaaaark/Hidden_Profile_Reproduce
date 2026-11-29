#!/bin/bash
#SBATCH --job-name=oracle15-gemma4
#SBATCH --partition=researchlong
#SBATCH --account=pradeepresearch
#SBATCH --qos=research-1-qos
#SBATCH --constraint=3090
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=12:00:00

set -euo pipefail
PROJECT_DIR="${HIDDENBENCH_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}"
cd "$PROJECT_DIR"
module purge
module load Python/3.11.11-GCCcore-13.3.0
module load CUDA/13.0.2
# Do not modify this environment while Qwen is running.
# Override GEMMA_VENV if Gemma needs a separate environment.
GEMMA_VENV="${GEMMA_VENV:-$PROJECT_DIR/.cluster_bundle/venv}"
PYTHON="$GEMMA_VENV/bin/python"
VLLM="$GEMMA_VENV/bin/vllm"
export PYTHONUNBUFFERED=1
export HF_HOME="${HF_HOME:-$PROJECT_DIR/.cluster_bundle/cache/huggingface}"
export HF_HUB_DISABLE_XET=1
export HF_HUB_OFFLINE=1
export VLLM_RPC_BASE_PATH="$(mktemp -d /tmp/hiddenbench-oracle-XXXXXX)"
export NO_PROXY="127.0.0.1,localhost${NO_PROXY:+,$NO_PROXY}"
export no_proxy="$NO_PROXY"

MODEL="google/gemma-4-E4B-it"
CONCURRENCY="${GEMMA_CONCURRENCY:-8}"
MAX_MODEL_LEN="${GEMMA_MAX_MODEL_LEN:-32768}"
MODE="${ORACLE_MODE:-full}"
case "$MODE" in
    smoke) DUPLICATIONS=1; TASK_ARGS=(--task-ids 1) ;;
    pilot) DUPLICATIONS=2; TASK_ARGS=(--task-ids 1,2,3,4,5) ;;
    full) DUPLICATIONS=10; TASK_ARGS=() ;;
    *) echo "Unknown ORACLE_MODE: $MODE" >&2; exit 2 ;;
esac
SOURCE_DIR="${ORACLE_SOURCE:-runs/oracle-gemma-${MODE}}"
OUTPUT_DIR="runs/oracle-rounds-gemma-${MODE}"
# Validate every requested source pair before loading a GPU model. This is read-only.
"$PYTHON" -m oracle_rounds.run --preset gemma --source-dir "$SOURCE_DIR" \
    --seed 2026 --duplications "$DUPLICATIONS" "${TASK_ARGS[@]}" --preflight
mkdir -p "$OUTPUT_DIR" .cluster_bundle/logs
# Keep the URL identical across jobs, because the resume manifest includes it.
PORT=18556
BASE_URL="http://127.0.0.1:$PORT/v1"
SERVER_LOG="$PROJECT_DIR/.cluster_bundle/logs/oracle-rounds-gemma-vllm-${SLURM_JOB_ID:-local}.log"
# Resolve the snapshot downloaded on the login node; no downloads during GPU allocation.
MODEL_PATH="${GEMMA_MODEL_PATH:-$($PYTHON -c 'from huggingface_hub import snapshot_download; print(snapshot_download("google/gemma-4-E4B-it", local_files_only=True))')}"
"$PYTHON" -c 'import socket; s = socket.socket(); s.bind(("127.0.0.1", 18556)); s.close()'
echo "model=$MODEL snapshot=$MODEL_PATH thinking=disabled mode=$MODE duplications=$DUPLICATIONS"
echo "output=$OUTPUT_DIR server_log=$SERVER_LOG"
echo "serving: max_num_seqs=$CONCURRENCY max_workers=$CONCURRENCY max_model_len=$MAX_MODEL_LEN gpu_memory_utilization=0.90"
echo 'sampling: temperature=1.0 max_tokens=1024 top_p=0.95 top_k=64 min_p=0 presence_penalty=0 frequency_penalty=0 repetition_penalty=1'
"$PYTHON" -c 'import torch, vllm; print("torch", torch.__version__, "vllm", vllm.__version__)'
nvidia-smi --query-gpu=name,memory.total --format=csv

SERVER_PID=""
RUN_PID=""
cleanup() {
    if [ -n "$RUN_PID" ]; then kill "$RUN_PID" 2>/dev/null || true; fi
    if [ -n "$SERVER_PID" ]; then kill "$SERVER_PID" 2>/dev/null || true; fi
    rm -rf -- "$VLLM_RPC_BASE_PATH"
}
trap cleanup EXIT
trap 'exit 143' TERM
trap 'exit 130' INT

# Explicit Google defaults for temperature/top-p/top-k in every request below.
# Other sampler settings stay neutral; all are recorded in the resume manifest.
"$VLLM" serve "$MODEL_PATH" \
    --served-model-name "$MODEL" \
    --host 127.0.0.1 --port "$PORT" \
    --tensor-parallel-size 1 \
    --language-model-only \
    --dtype bfloat16 \
    --max-model-len "$MAX_MODEL_LEN" \
    --max-num-seqs "$CONCURRENCY" \
    --gpu-memory-utilization 0.90 \
    --generation-config vllm \
    --default-chat-template-kwargs '{"enable_thinking":false}' \
    > "$SERVER_LOG" 2>&1 &
SERVER_PID=$!
READY=0
for ((attempt=0; attempt<180; attempt++)); do
    if ! kill -0 "$SERVER_PID" 2>/dev/null; then
        echo "vLLM exited before readiness. See $SERVER_LOG" >&2
        tail -n 80 "$SERVER_LOG" >&2
        exit 1
    fi
    if curl --noproxy '*' --silent --fail --max-time 2 "http://127.0.0.1:$PORT/health" >/dev/null; then
        READY=1
        break
    fi
    sleep 5
done
if [ "$READY" -ne 1 ]; then
    echo "vLLM startup timed out. See $SERVER_LOG" >&2
    exit 1
fi

# Record immutable serving identity without touching model weights or environments.
IDENTITY_FILE="$(mktemp /tmp/oracle-serving-XXXXXX.json)"
"$PYTHON" - "$MODEL_PATH" "$CONCURRENCY" "$MAX_MODEL_LEN" "$IDENTITY_FILE" <<'PYIDENTITY'
import json, sys, torch, vllm
from pathlib import Path
identity = dict(snapshot=str(Path(sys.argv[1]).resolve()), max_num_seqs=int(sys.argv[2]),
                max_model_len=int(sys.argv[3]), torch_version=torch.__version__, vllm_version=vllm.__version__,
                tensor_parallel_size=1, gpu_memory_utilization=0.90, generation_config='vllm',
                language_model_only=True, enable_thinking=False)
Path(sys.argv[4]).write_text(json.dumps(identity, sort_keys=True, indent=2))
PYIDENTITY
"$PYTHON" -m oracle_rounds.run \
    --preset gemma --source-dir "$SOURCE_DIR" --base-url "$BASE_URL" \
    --benchmark data/benchmark.json --server-identity "$IDENTITY_FILE" \
    --seed 2026 --duplications "$DUPLICATIONS" --max-workers "$CONCURRENCY" \
    "${TASK_ARGS[@]}" --output-dir "$OUTPUT_DIR" &
RUN_PID=$!
wait "$RUN_PID"
RUN_PID=""
rm -f -- "$IDENTITY_FILE"
echo "Completed Oracle rounds 3/5/10/15 and automatic analysis: $OUTPUT_DIR"
