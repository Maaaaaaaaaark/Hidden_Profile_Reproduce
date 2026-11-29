#!/bin/bash
#SBATCH --job-name=oracle15-deepseek
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=12:00:00

set -euo pipefail
PROJECT_DIR="${HIDDENBENCH_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}"
cd "$PROJECT_DIR"
module purge
module load Python/3.11.11-GCCcore-13.3.0
source .venv-api/bin/activate
: "${DEEPSEEK_API_KEY:?Set DEEPSEEK_API_KEY before submitting}"
export PYTHONUNBUFFERED=1

MODE="${ORACLE_MODE:-full}"
case "$MODE" in
    smoke) DUPLICATIONS=1; TASK_ARGS=(--task-ids 1) ;;
    pilot) DUPLICATIONS=2; TASK_ARGS=(--task-ids 1,2,3,4,5) ;;
    full) DUPLICATIONS=10; TASK_ARGS=() ;;
    *) echo "Unknown ORACLE_MODE: $MODE" >&2; exit 2 ;;
esac
SOURCE_DIR="${ORACLE_SOURCE:-runs/oracle-deepseek-${MODE}}"
OUTPUT_DIR="runs/oracle-rounds-deepseek-${MODE}"
echo "model=deepseek-flash thinking=disabled mode=$MODE duplications=$DUPLICATIONS"
echo "output=$OUTPUT_DIR"
# API key is read from the environment; it is never written into results.
# DeepSeek does not receive a generation seed. Task/seed identifies assignment and replication.
python -m oracle_rounds.run \
    --preset deepseek --source-dir "$SOURCE_DIR" --api-key-env DEEPSEEK_API_KEY \
    --benchmark data/benchmark.json --seed 2026 --duplications "$DUPLICATIONS" \
    --max-workers "${DEEPSEEK_CONCURRENCY:-1}" \
    "${TASK_ARGS[@]}" --output-dir "$OUTPUT_DIR"
echo "Completed Oracle rounds 3/5/10/15 and automatic analysis: $OUTPUT_DIR"
