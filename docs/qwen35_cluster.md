# Qwen3.5-27B-FP8 on one L40S

This is the second model for the existing Exchange–Decide ablation. All prompts,
vote parsing, scoring, five trajectories (A0–A7 plus Full pre), task assignments,
duplications and checkpoint rounds use the existing code.

The script requests **one L40S 48GB, 8 CPUs, 64GB host RAM, 12 hours**. Host RAM
is separate from GPU memory. One vLLM server serves up to **16 independent
trajectories** concurrently, with separate agent message histories. Agents inside
each trajectory still speak and vote in the original order. GPU execution must be checked on the cluster; local tests
only verify experiment logic and interruption recovery.

## Prepare once on the login node

```bash
cd /common/home/users/y/yh.liang.2026/Project/HiddenBench_ICML
git pull --ff-only origin deepseek-ablation
module purge
module load Python/3.11.11-GCCcore-13.3.0
module load CUDA/13.0.2

# Reuse the GPU environment, not the CPU-only .venv-api.
python -m venv .cluster_bundle/venv
.cluster_bundle/venv/bin/python -m pip install --upgrade vllm
.cluster_bundle/venv/bin/python -m pip install -e '.[dev,analysis]'
.cluster_bundle/venv/bin/python -m pytest -q

mkdir -p .cluster_bundle/logs
.cluster_bundle/venv/bin/python -m pip freeze > .cluster_bundle/logs/qwen35-environment.txt

export HF_HOME="$PWD/.cluster_bundle/cache/huggingface"
export HF_HUB_DISABLE_XET=1
unset HF_HUB_OFFLINE
.cluster_bundle/venv/bin/hf download Qwen/Qwen3.5-27B-FP8
```

Keep this environment and downloaded snapshot for smoke, pilot, full and resumed
jobs; do not upgrade them in the middle of an experiment. The model needs tens
of GB of storage. `HF_HOME` may instead point to a persistent scratch cache, but
use that same value for download and submission. The job logs the resolved
snapshot path, GPU, vLLM/PyTorch versions and Git commit. If needed, export
`QWEN_MODEL_PATH` as the absolute path to that downloaded snapshot. The GPU job
uses offline loading and never re-downloads weights.

## Submit and view progress

```bash
cd /common/home/users/y/yh.liang.2026/Project/HiddenBench_ICML
mkdir -p .cluster_bundle/logs
SUBMIT_RESULT=$(HIDDENBENCH_MODE=smoke sbatch --parsable \
  --export=ALL --chdir="$PWD" \
  --output="$PWD/.cluster_bundle/logs/qwen35-%j.out" \
  --error="$PWD/.cluster_bundle/logs/qwen35-%j.err" \
  scripts/run_qwen35_cluster.slurm)
QWEN_JOB="${SUBMIT_RESULT%%;*}"
echo "QWEN_JOB=$QWEN_JOB"
squeue -j "$QWEN_JOB"
tail -n 60 -F ".cluster_bundle/logs/qwen35-${QWEN_JOB}.out"
```

Server startup details are in `.cluster_bundle/logs/qwen35-vllm-<job-id>.log`.
Use `pilot` (first five tasks, two duplications), then `full` (65 tasks, ten
duplications) in the same submission command. Smoke contains all five trajectories,
including the 20-round free trajectory. Check JSON votes, truncation, memory and
runtime before full. Twelve hours is a per-job limit, not an estimate of full runtime.

Smoke has only five trajectories and cannot exercise 16-way concurrency. Use the
50-trajectory pilot to check sustained throughput and KV cache pressure, including
its later, longer rounds. More concurrency is not necessarily faster: frequent
vLLM cache preemption/recomputation can reduce throughput. This is distinct from
Slurm preemption of the entire job. If needed, submit with `QWEN_CONCURRENCY=8`
alongside `HIDDENBENCH_MODE=pilot`; that sets both `--max-num-seqs` and
`--max-workers`. The default is 16; do not assume a 16x speedup.

Results are written to `runs/ablation-qwen35-27b-fp8-<mode>/`, including:

- `Qwen_Qwen3.5-27B-FP8.jsonl`: completed trajectories;
- `Qwen_Qwen3.5-27B-FP8.calls.jsonl`: API attempts and tokens;
- `Qwen_Qwen3.5-27B-FP8.manifest.json`: settings checked on resume;
- `ablation_analysis.md`: report, generated after all trajectories finish.

## Resume after preemption

Resubmit the **same command with the same mode**. No resume flag is needed.
The server reloads weights, then the experiment prints, for example:

```text
Resume: 1200 saved trajectories; 2050 remaining
```

Completed, saved trajectories are skipped. Any trajectories not yet saved when
interrupted restart from their beginnings; with concurrency this can be multiple
trajectories. There is no within-round checkpoint. This applies to manual
resubmission after preemption, time limits or interruption; the script does not
automatically submit another job. Do not submit two jobs into the same output
directory at once.

Each completed result is flushed and fsynced. If interrupted while appending,
an unfinished final JSONL record is backed up to a unique `.partial` file before
the tail is removed. A valid final record missing only a newline is retained.
The same tail repair applies to call/failure logs. Earlier complete lines are
never silently discarded. Backups are excluded from report inputs.

The call log includes attempts from interrupted trajectories as well as resumed
work, so its total is actual **recorded** generation usage rather than the cost
of only the final completed trajectories. A request interrupted before logging
may have unrecorded usage; a `.partial` backup is not a zero-token request.

## Fixed generation and serving settings

- Model: `Qwen/Qwen3.5-27B-FP8`, official FP8 weights, text-only serving.
- Thinking disabled with `chat_template_kwargs.enable_thinking=false`.
- Temperature 0.7, maximum output 1024, seed 2026 for task/fact ordering
  (not a per-request generation seed), as in DeepSeek. Up to 16 concurrent
  trajectories for local GPU batching, instead of the DeepSeek script's one.
- The old DeepSeek request left top-p and other sampler options to the provider.
  For local vLLM, explicitly use neutral defaults: top-p 1, top-k -1 (off),
  min-p 0, presence/frequency penalties 0, repetition penalty 1. These are logged
  and stored in the manifest; they are not a claim about undisclosed DeepSeek
  server settings. `--generation-config vllm` avoids loading different sampling
  defaults from the Qwen checkpoint.
- Serving: one GPU, maximum sequence length 65536 including output, up to 16
  active sequences, GPU memory utilization 0.90. This does not reserve 65536
  tokens for each request or guarantee that 16 full-length requests fit together.
  No automatic prompt truncation. `QWEN_MAX_MODEL_LEN` can override the limit.
  Serving values are printed in each job log. Concurrency affects scheduling and
  potentially stochastic outputs, so report it and keep it fixed for the full run
  when possible; changing concurrency alone does not block resuming saved results.
- Fixed URL `http://127.0.0.1:18355/v1` so a new Slurm job ID or node does not
  change the resume manifest. The script refuses to bind an already used port.
- The client uses a dummy local API key (`EMPTY`); no paid API key is required.

Serving references: [official model card](https://huggingface.co/Qwen/Qwen3.5-27B-FP8)
and [vLLM generation configuration](https://docs.vllm.ai/en/latest/cli/serve/#--generation-config).
See also [vLLM throughput and cache tuning](https://docs.vllm.ai/en/latest/configuration/optimization/).
