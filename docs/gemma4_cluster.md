# Gemma 4 E4B on one RTX 3090

Third model: `google/gemma-4-E4B-it`, original BF16 weights, text-only,
non-thinking. All experiment prompts, voting, scoring and trajectories reuse the
existing ablation code. Full runs use 65 tasks, ten duplications, five trajectories
(3250 saved results), producing A0–A7 and Full pre.

These settings are fixed across Gemma baseline, all ablations and Full pre.
They differ from the existing DeepSeek/Qwen sampling settings; this is a
cross-model extension, not an exact reproduction of the paper's model setup
or a claim that the defaults are optimal for HiddenBench. Prioritize within-model
comparisons and report each model's settings.

## Resources and concurrent experiments

`scripts/run_gemma4_cluster.slurm` requests one **RTX 3090 24GB**, eight CPUs,
64GB host RAM and 12 hours. Host RAM is not GPU memory. Defaults:

- `GEMMA_CONCURRENCY=8`: both vLLM max-num-seqs and client max-workers.
- `GEMMA_MAX_MODEL_LEN=32768`: total input plus output limit.
- BF16, GPU memory utilization 0.90, no multimodal encoders.
- Temperature 1.0, top-p 0.95, top-k 64: Google's published generation defaults.
  Output limit 1024, thinking disabled.
- These three sampling values are sent explicitly in every request. Min-p is 0,
  presence/frequency penalties are 0, and repetition penalty is 1. The server
  uses `--generation-config vllm` to avoid inheriting other checkpoint defaults. Task/fact-order seed is 2026, not a generation seed.

Eight-way concurrency is a starting point for the smaller GPU, not a promise
that eight 32K requests fit. Smoke tests startup and all five trajectories;
pilot tests 50 trajectories and sustained concurrency. Inspect memory, long-round
latency and failures before full. `GEMMA_CONCURRENCY=16` is available if pilot
shows sufficient room; more concurrency can instead increase recomputation and
timeouts. Keep the chosen settings fixed for the full experiment where possible.
If 32K itself cannot fit, inspect the server log before changing limits. Do not
silently shorten histories or quantize the model to make the run pass.

Qwen keeps port 18355; Gemma uses 18356. Each job requests its own GPU. Separate
logs and outputs prevent their resume state from mixing. Scheduling determines
when both can actually run. Do not run two Gemma jobs in the same mode concurrently.

## Prepare on the login node

```bash
cd /common/home/users/y/yh.liang.2026/Project/HiddenBench_ICML
git pull --ff-only origin deepseek-ablation
module purge
module load Python/3.11.11-GCCcore-13.3.0
module load CUDA/13.0.2

export GEMMA_VENV="$PWD/.cluster_bundle/venv"
"$GEMMA_VENV/bin/python" -c 'import torch, vllm; print(torch.__version__, vllm.__version__); from vllm import ModelRegistry; print("Gemma4 supported:", "Gemma4ForConditionalGeneration" in ModelRegistry.get_supported_archs())'
"$GEMMA_VENV/bin/python" -m pytest -q

export HF_HOME="/common/scratch/users/y/yh.liang.2026/hiddenbench_hf"
export HF_HUB_DISABLE_XET=1
unset HF_HUB_OFFLINE
mkdir -p "$HF_HOME" .cluster_bundle/logs
"$GEMMA_VENV/bin/hf" download google/gemma-4-E4B-it
"$GEMMA_VENV/bin/python" -m pip freeze > .cluster_bundle/logs/gemma4-environment.txt
```

**Do not upgrade the shared Qwen environment while Qwen is queued or running.**
If the installed vLLM lacks Gemma4 support, create a separate environment:

```bash
python -m venv .cluster_bundle/venv-gemma4
export GEMMA_VENV="$PWD/.cluster_bundle/venv-gemma4"
"$GEMMA_VENV/bin/python" -m pip install --no-cache-dir vllm -e '.[dev,analysis]'
```

Repeat the support check, tests and environment recording with that environment.
A successful registry check is not a GPU smoke test. Keep the chosen environment
and snapshot unchanged across smoke, pilot, full and resumed jobs.

The downloaded weights are about 16GB. With the commands above they live in
**scratch, outside HiddenBench_ICML**; deleting the project will not delete them.
Use the same HF_HOME when downloading and submitting. No paid API key is needed.
An optional `GEMMA_MODEL_PATH` can point to the exact downloaded snapshot; the job
logs its resolved path and loads offline. Shared HF_HOME stores each model in a
separate repository directory.

## Submit smoke, then pilot, then full

```bash
cd /common/home/users/y/yh.liang.2026/Project/HiddenBench_ICML
export HF_HOME="/common/scratch/users/y/yh.liang.2026/hiddenbench_hf"
# Keep GEMMA_VENV exported if using the separate Gemma environment.
export GEMMA_CONCURRENCY=8
export GEMMA_MAX_MODEL_LEN=32768
mkdir -p .cluster_bundle/logs
MODE=smoke
SUBMIT_RESULT=$(HIDDENBENCH_MODE="$MODE" sbatch --parsable \
  --export=ALL --chdir="$PWD" --time=12:00:00 \
  --output="$PWD/.cluster_bundle/logs/gemma4-%j.out" \
  --error="$PWD/.cluster_bundle/logs/gemma4-%j.err" \
  scripts/run_gemma4_cluster.slurm)
GEMMA_JOB="${SUBMIT_RESULT%%;*}"
echo "GEMMA_JOB=$GEMMA_JOB"
squeue -j "$GEMMA_JOB"
tail -n 60 -F ".cluster_bundle/logs/gemma4-${GEMMA_JOB}.out"
```

Change MODE to `pilot` (five tasks, two duplications), then `full`. Twelve hours
is a job limit, not a runtime estimate. Server startup details are in
`.cluster_bundle/logs/gemma4-vllm-<job-id>.log`; errors are in `gemma4-<job-id>.err`.

Results: `runs/ablation-gemma4-e4b-<mode>/`:

- `google_gemma-4-E4B-it.jsonl`: saved completed trajectories.
- `google_gemma-4-E4B-it.calls.jsonl`: call attempts and token usage.
- `google_gemma-4-E4B-it.manifest.json`: resume configuration.
- `ablation_analysis.md`: report after all trajectories finish.

## Resume after interruption

After the old job ends, resubmit the same mode with the same configuration.
Completed saved trajectories are skipped automatically. Unfinished trajectories
restart from their beginning, potentially up to eight at once with this default;
there is no checkpoint inside a discussion. Existing JSONL tail repair preserves
valid records and backs up an incomplete final record before retrying. Each saved
result is flushed and fsynced. The script does not automatically resubmit itself.

Call logs include recorded attempts from interrupted work, not only successful
final trajectories. Requests killed before logging may have unrecorded usage.
Do not delete output files when resuming, and do not point Gemma at Qwen outputs.

References: [official model](https://huggingface.co/google/gemma-4-E4B-it),
[Google generation defaults](https://huggingface.co/google/gemma-4-E4B-it/blob/main/generation_config.json),
[vLLM Gemma4 recipe](https://docs.vllm.ai/projects/recipes/en/stable/Google/Gemma4.html).
