# Oracle discussion-length continuation: rounds 3, 5, 10, 15

This independent module **only extends the Oracle branch** of the existing two-round paired experiment. It leaves `oracle_experiment/`, existing jobs, source results, model weights, prompts, and ordinary-discussion branches unchanged.

## Fixed design

- Three models, independently submitted: Qwen, Gemma, DeepSeek.
- Full mode: all **65 tasks × 10 seeds (2026–2035)** per model, 650 trajectories per model.
- Reuse each completed source pair's exact fact assignment, initial votes/rationales, verbatim Oracle broadcast, and two discussion rounds.
- Continue one shared discussion path from round 3 through round 15. Do **not** run four separate trajectories from scratch.
- Record private votes on snapshots after rounds **3, 5, 10, 15**. No Decide. Votes and voting rationales are never added to any agent's discussion history.
- Retain the source immediate-broadcast checkpoint (round 0) and source round-2 final votes in the analysis, giving a 0/2/3/5/10/15 curve.

An agent's round-2 state is reconstructed from its original system prompt plus its own recorded user/assistant discussion turns. The reconstructed history hash must equal the source history hash. Source final votes and the immediate checkpoint are not appended. Subsequent speaking order and peer-message visibility match the original sequential free-discussion implementation exactly.

All four new voting batches execute **after the round-15 discussion has been generated**, using saved histories from the requested round. This prevents extra diagnostic calls from perturbing later discussion generation. Earlier checkpoints cannot see future messages. The source round-2 vote is reused rather than sampled again.

## Upload safely while Qwen is running

Upload **only the new `oracle_rounds/` folder** into the existing cluster project root alongside `oracle_experiment/`, `src/`, and `data/`. Do not overwrite `oracle_experiment/` or any active output directory. The original runner hashes only its own directory and original `src/`; adding this sibling directory does not change its resume fingerprint.

Expected source directories (the original jobs' outputs):

```text
runs/oracle-qwen-full/
runs/oracle-gemma-full/
runs/oracle-deepseek-full/
```

Every requested source pair must be complete before extension starts. The runner validates source manifests, benchmark/code hashes, original package versions, reconstructed histories, and round-2 vote usage caches **before any model requests**. Missing source pairs are never silently resampled or dropped. If your previous job timed out, first resume that source job to completion.

## Submit the three jobs

Run these commands from Bash on the cluster:

```bash
cd /path/to/HiddenBench_ICML
export HIDDENBENCH_ROOT="$PWD"

# If not already set in the current shell:
read -r -s -p 'DeepSeek API key: ' DEEPSEEK_API_KEY
export DEEPSEEK_API_KEY
printf '\n'

# Gemma and DeepSeek: submit when their respective two-round source runs are complete.
sbatch --export=ALL,ORACLE_MODE=full oracle_rounds/scripts/run_gemma.slurm
sbatch --export=ALL,ORACLE_MODE=full oracle_rounds/scripts/run_deepseek.slurm

# Qwen is still running: replace 123456 with the CURRENT two-round Qwen job ID.
QWEN_SOURCE_JOB=123456
sbatch --dependency=afterok:${QWEN_SOURCE_JOB} --export=ALL,ORACLE_MODE=full oracle_rounds/scripts/run_qwen.slurm
```

Find the current job ID with `squeue -u "$USER"`. The dependency delays only the Qwen continuation until its own source job exits successfully. It does not stop, modify, or attach to that job, and does not serialize the three models with one another. If the source job fails/times out, its `afterok` continuation will not start; finish the source using its resume command, then submit a continuation depending on the new source job ID (and cancel the obsolete dependent job if necessary).

If all three source runs have already completed:

```bash
sbatch --export=ALL,ORACLE_MODE=full oracle_rounds/scripts/run_qwen.slurm
sbatch --export=ALL,ORACLE_MODE=full oracle_rounds/scripts/run_gemma.slurm
sbatch --export=ALL,ORACLE_MODE=full oracle_rounds/scripts/run_deepseek.slurm
```

The jobs can run concurrently when the scheduler has resources. Qwen uses its existing L40S environment, Gemma its existing 3090 environment, and DeepSeek its existing CPU/API environment. Ports **18555** and **18556** are separate from the original two-round jobs. No environment installations or weight downloads take place in these scripts.

Preserve any model-path, environment, max-model-length and concurrency overrides you used for the source jobs (`QWEN_MODEL_PATH`, `GEMMA_MODEL_PATH`, `GEMMA_VENV`, `QWEN_MAX_MODEL_LEN`, `GEMMA_MAX_MODEL_LEN`, `QWEN_CONCURRENCY`, `GEMMA_CONCURRENCY`). Local serving identity must match the source. The runner inherits the source's model, temperature, output-token limit, sampling settings and thinking configuration. The local endpoint port may change; the manifest records that change.

If a source directory is located elsewhere, set it **per job**, for example:

```bash
ORACLE_SOURCE=/path/to/qwen-two-round-results sbatch --export=ALL,ORACLE_MODE=full oracle_rounds/scripts/run_qwen.slurm
```

`ORACLE_MODE=smoke` selects task 1 / seed 2026 and looks in `runs/oracle-MODEL-smoke/`; `pilot` selects tasks 1–5 / seeds 2026–2027. To smoke-test an already complete full source, pass `ORACLE_SOURCE=/path/to/oracle-MODEL-full` with `ORACLE_MODE=smoke`. These extensions have separate output directories from full mode.

## Read-only preflight

This can run on the login node before scheduling a GPU job; it makes no API calls and writes no experiment results:

```bash
.cluster_bundle/venv/bin/python -m oracle_rounds.run --preset qwen --source-dir runs/oracle-qwen-full --preflight
.cluster_bundle/venv/bin/python -m oracle_rounds.run --preset gemma --source-dir runs/oracle-gemma-full --preflight
.venv-api/bin/python -m oracle_rounds.run --preset deepseek --source-dir runs/oracle-deepseek-full --preflight
```

Use the original `GEMMA_VENV/bin/python` instead for Gemma if its source used a separate environment. A source-incomplete error is expected while its source job is still running.

## Outputs and automatic analysis

```text
runs/oracle-rounds-qwen-full/
runs/oracle-rounds-gemma-full/
runs/oracle-rounds-deepseek-full/
    manifest.json
    pairs/task-001-seed-2026/
        source_snapshot.json       # Frozen copy and provenance of this source pair
        round-03.json ... round-15.json
        vote-03.json
        vote-05.json
        vote-10.json
        vote-15.json
        result.json
    calls/.../attempt-0001.json     # Exact request/response/usage/error record
    calls/.../complete.json         # Successful-call cache
    comparison.txt
    summary.json
    round_curve.csv
    per_pair_round.csv
    per_task_round.csv
    latest_failures.json
```

Analysis runs automatically after evaluation. It reports average decision accuracy, strict-majority accuracy, input/output/total tokens, paired changes between checkpoints and relative to round 2, and wrong→right / right→wrong transitions.

The primary curve uses **the identical complete task/seed cohort at all six points**. If some continuations fail, their round-0 and round-2 scores are also excluded from that curve so missing late runs cannot create a false improvement through changing denominators. The missing pair IDs and complete counts are explicit. An incomplete subset may still be selected by failure patterns and should not be presented as the full experiment.

Accuracy is averaged within task, then equally across tasks. Strict majority means more than half of agents are correct; a tie fails. Confidence intervals use 5,000 whole-task bootstrap resamples, not independent agent votes or seeds. Multiple round contrasts are exploratory; intervals are not multiplicity adjusted.

### Two distinct cost views

1. **Standalone cost through round R:** source initial votes + source Oracle discussion rounds 1–2 + added discussion through R + the private vote at R. Earlier/later diagnostic votes are excluded. Round-2 final-vote cost is subtracted before adding a later checkpoint's vote cost; source usage caches make this subtraction auditable.
2. **Actual additional spending for this job:** every newly generated discussion and checkpoint request, including recorded retries and incomplete runs. Existing source calls are never billed again. Do not sum standalone curve points to estimate the job bill.

Round 0's standalone accounting includes initial votes plus the immediate-broadcast vote. The 2-round source ordinary branch is not charged to the Oracle standalone curve or to new-job spending. Attempts with no returned usage remain explicitly unknown, not zero-cost.

## Resume and limits

Each discussion round, vote batch, and successful request is cached atomically. After the 12-hour job limit or a transient interruption, resubmit the same continuation command. The same source/manifest/settings must remain available; earlier successes and initial states are not regenerated. Source snapshots are read-only inputs to continuation.

The experiment retains the full original history. It does **not** silently truncate context, shorten responses, summarize messages, or change sampling settings to force a 15-round completion. If a provider reports context-capacity/configuration errors, inspect the logs and failures rather than treating those cases as wrong answers. The local model context limits remain those of the source experiment. No additional checkpoints are injected into discussion to handle such errors.

Qwen/Gemma use deterministic per-call seed keys for later discussion rounds; provider/batching determinism is not guaranteed. DeepSeek has assignment/run seeds but no API generation seed. Extending an API experiment later also cannot guarantee an unchanged hidden provider backend; actual model responses/usage remain logged. Interpret results as a controlled continuation of information histories, not a guarantee of bitwise rerunning one original server session.

This module does not extend ordinary discussion. Your earlier free-discussion data can be shown separately, but a strict Oracle-versus-ordinary length comparison still requires checking matched task/seed assignments, initial votes, prompts, sampling settings and aggregation. Within the new Oracle curve, the reused prefix and later histories are paired exactly.

To regenerate analysis without any model calls:

```bash
.cluster_bundle/venv/bin/python -m oracle_rounds.analyze --output-dir runs/oracle-rounds-qwen-full
.cluster_bundle/venv/bin/python -m oracle_rounds.analyze --output-dir runs/oracle-rounds-gemma-full
.venv-api/bin/python -m oracle_rounds.analyze --output-dir runs/oracle-rounds-deepseek-full
```

Local synthetic tests:

```bash
python -m pytest -q oracle_rounds/tests oracle_experiment/tests tests
```

No live model/API calls are made by these tests. They cover source immutability, exact history reconstruction, old-protocol speaking parity through round 15, isolation from both earlier votes and future messages, successful-call reuse after interruption, source completion gates, task/seed matching, and correct standalone/incremental token accounting.
