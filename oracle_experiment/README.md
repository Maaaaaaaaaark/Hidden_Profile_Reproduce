# Paired Oracle Disclosure Experiment

This is an additive evaluation module. It does not edit the original HiddenBench runners, prompts, models, datasets, or existing results. It does not train or modify any model.

## Research question and comparison

**Does making all distributed private evidence available verbatim improve subsequent collective decisions, and does further discussion preserve that benefit?**

For each model, evaluate all 65 tasks with 10 assignment/run seeds (2026–2035): **650 paired units per model**. The three models together produce 1,950 pairs, 3,900 final discussion branches, and 1,950 additional checkpoint vote batches. Every batch contains one private vote per agent, not a single vote for the whole group.

Each pair starts by generating the fact assignment and initial votes **once**. Both discussion branches reuse the exact same initial votes, rationales, local facts, and original system prompts.

| Condition / checkpoint | Information and procedure | Discussion rounds | Decide |
|---|---|---:|---|
| Shared initial vote | Each agent sees only its original local information | 0 | No |
| Ordinary baseline | Original free discussion, with initial-vote reminders | 2 | No |
| Oracle immediate checkpoint | Original local information + initial-vote reminder + raw program broadcast; private vote before observing any discussion | 0 | No |
| Oracle discussion | Same baseline discussion, with the raw program broadcast included in every agent's first discussion input | 2 | No |

The ordinary baseline is the original **free-discussion protocol truncated after two rounds**, not the 15-round A0 score, not A1/A2/A3 instructions, and not MAS_ReAct Post/Respond. Speakers are sequential, matching `speak_round`: later speakers in round 1 see preceding speakers; in round 2 each agent sees the latest available message from each other agent. The final vote uses the existing retained history and the complete final-round transcript. No intermediate votes are broadcast.

### Broadcast policy

The program copies **all** `assigned_hidden_information` strings in agent order. It does not select facts based on the correct answer, shorten them, add interpretations, or ask an LLM to rewrite them. The neutral packet is headed “Additional information originally supplied to participants” and identifies the participant originally given each fact. It is program-provided context, never an assistant message attributed to an agent.

Each Oracle agent gets the same packet in its first discussion user message, after its identical initial-vote reminder and before the ordinary discussion instruction. The packet remains in that agent's retained history. Each agent's own private fact is therefore present both in its original system facts and in the broadcast; this is intentional and recorded.

### Isolated immediate vote

The checkpoint is defined by **information available immediately after broadcast**, not by wall-clock execution order. It uses a fresh copy of the original system history, the shared initial-vote reminder, the raw packet, and the original final-vote template with “No discussion has occurred.” It contains no discussion, no other agents' votes, and no subsequent final answers.

For isolation, these calls execute **after both discussion branches**. Their outputs are saved separately and are never fed back into either branch. This avoids adding checkpoint calls between generation steps of the primary experiment. Branch order alternates by `(task_id + seed) % 2`, independently of outcomes.

## Upload and run

Upload the new `oracle_experiment/` directory into your existing cluster `HiddenBench_ICML/` project, alongside `src/`, `data/`, and `scripts/`. Keep the project files and model snapshots used in the existing experiments. The new module loads the local `src/` checkout first, avoiding an accidentally installed older package.

The scripts reuse your existing environments and locally cached model snapshots. They do not install packages, download weights, or update environments during a job:

- Qwen: `.cluster_bundle/venv`, one L40S, port 18455; temperature 0.7; 1,024 output tokens per call; concurrency 16.
- Gemma: `GEMMA_VENV` or `.cluster_bundle/venv`, one RTX 3090, port 18456; temperature 1.0; 1,024 output tokens per call; concurrency 8.
- DeepSeek: `.venv-api`, CPU job, `deepseek-flash` API; temperature 0.7; 1,024 output tokens per call; concurrency 1 by default.

All three disable thinking, matching the original project scripts. Top-p/top-k and other local sampler settings are retained from those scripts. Slurm partition, account, QoS, modules, and GPU constraints also retain the existing project settings. Edit the new scripts' resource directives if your cluster allocation differs, before starting the experiment.

From the cluster project root:

```bash
cd /path/to/HiddenBench_ICML

# Enter the existing API key without placing it in shell history or source files.
read -r -s -p 'DeepSeek API key: ' DEEPSEEK_API_KEY
export DEEPSEEK_API_KEY
printf '\n'

# These jobs have no dependencies and can run concurrently when resources are available.
sbatch --export=ALL,ORACLE_MODE=full oracle_experiment/scripts/run_qwen.slurm
sbatch --export=ALL,ORACLE_MODE=full oracle_experiment/scripts/run_gemma.slurm
sbatch --export=ALL,ORACLE_MODE=full oracle_experiment/scripts/run_deepseek.slurm
```

`full` is also the default. `ORACLE_MODE=smoke` runs task 1 with seed 2026; `pilot` runs tasks 1–5 with seeds 2026–2027. These use separate output directories and cannot contaminate full results. A smoke job per model is useful to verify the existing cluster environment, especially API model availability. It is optional and not a prerequisite dependency between the three full jobs.

To select existing snapshots or tune capacity **before the first job**:

```bash
export QWEN_MODEL_PATH=/path/to/existing/qwen/snapshot
export GEMMA_MODEL_PATH=/path/to/existing/gemma/snapshot
# Optional environment/capacity overrides:
# export GEMMA_VENV=/path/to/existing/gemma/venv
# export QWEN_CONCURRENCY=16
# export GEMMA_CONCURRENCY=8
# export DEEPSEEK_CONCURRENCY=1
```

The API job is a live paid evaluation; no paid calls are made by the local tests. The old $10 content-review budget is not a runtime spending cap for this separately submitted experiment.

### Results and automatic analysis

Each job automatically generates its analysis after evaluation. No second submission is required.

```text
runs/oracle-qwen-full/
runs/oracle-gemma-full/
runs/oracle-deepseek-full/
    manifest.json                 # Frozen config, code/prompt hashes, task/seed plan, serving identity
    pairs/task-001-seed-2026/
        initial.json              # Single shared initial state and votes
        baseline.json             # Two ordinary discussion rounds and final votes
        oracle.json               # Raw packet, two Oracle discussion rounds and final votes
        checkpoint.json           # Isolated post-broadcast immediate votes
        pair.json                 # Complete paired result
    calls/.../attempt-0001.json    # Exact request, raw response, actual usage, finish status, seed
    calls/.../complete.json        # Durable successful-call cache
    summary.json
    comparison.txt
    per_pair.csv
    per_task.csv
    latest_failures.json
```

The main contrasts are Oracle final minus ordinary final, immediate checkpoint minus initial, and Oracle final minus immediate checkpoint. Summary outputs are English. Accuracy is averaged within task and then across tasks. Strict majority requires **more than half** the agents to vote correctly; ties count as incorrect. Confidence intervals resample tasks, not agent votes or seeds (5,000 bootstrap replicates). Agent-level wrong-to-right/right-to-wrong counts are also saved; baseline-to-Oracle changes are explicitly cross-arm comparisons.

Token accounting has two views:

1. Comparable standalone branch cost = initial-vote cost + that branch's two discussion rounds + final votes. The extra diagnostic checkpoint is excluded from both branch costs.
2. Actual experiment cost = shared initial calls once + both discussion branches + checkpoint calls + recorded retry overhead, including incomplete pairs.

Input and output tokens are reported separately. The checkpoint token row is its **incremental diagnostic cost**, not the cost of a standalone complete decision procedure. If a timeout or connection error returned no usage, the unknown attempt is explicitly counted; known token totals must then be treated as a lower bound, not the full invoice.

### Resume and failure behavior

Resubmit the **same command** after time limits or transient errors. Initial votes and all successfully completed calls are reused, not regenerated. Failed calls can make up to three new attempts per invocation; previous failures and usage remain archived. Empty, invalid-JSON, invalid-vote and length-limited outputs are not silently accepted as complete results. Fatal endpoint/authentication/configuration errors stop starting new pairs.

Configuration, task/seed selection, code hashes, client versions, worker count, and serving identity must match the saved manifest. Changes require a new output directory. Do not delete caches to “repair” failed votes. One process holds an exclusive lock per output directory; different models use independent directories and local-server ports.

Qwen and Gemma send matching request seeds at homologous calls in the two branches. DeepSeek receives **no generation-seed parameter**: its run seeds control assignments and identify replications only. Shared initial votes remain exact in all models. Request seeds do not guarantee bitwise deterministic sampling across hardware, providers, or dynamic batches.

To inspect partial results after an interrupted job without making new API calls:

```bash
.cluster_bundle/venv/bin/python -m oracle_experiment.analyze --output-dir runs/oracle-qwen-full
.cluster_bundle/venv/bin/python -m oracle_experiment.analyze --output-dir runs/oracle-gemma-full
.venv-api/bin/python -m oracle_experiment.analyze --output-dir runs/oracle-deepseek-full
```

## What this experiment can establish

- A paired Oracle improvement supports the value of reliably exposing the distributed facts under this particular broadcast intervention.
- High immediate accuracy followed by lower Oracle final accuracy shows that subsequent discussion can degrade decisions despite the raw evidence being available.
- Low immediate accuracy shows that availability alone is insufficient under the retained local context and initial-vote framing.

The experiment changes the availability, placement, provenance, and exact wording of evidence together. It does **not** identify the fraction of all errors caused solely by nondisclosure. The immediate checkpoint also uses a different information/voting context from the initial vote; it is a diagnostic, not an isolated causal effect of wording. Oracle final versus checkpoint adds discussion history and generation, not merely additional facts. Full Profile presents information differently and need not have identical accuracy. The primary causal comparison is the newly run ordinary-versus-Oracle pair, not old aggregate percentages from different protocols or runs.

## Local verification (no model calls)

Use a development Python environment with the original project dependencies plus pytest. Analysis itself uses only the standard library.

```bash
python -m pytest -q oracle_experiment/tests tests
python -m oracle_experiment.run --preset qwen --mock --task-ids 1,4 --duplications 2 --max-workers 2 --output-dir /tmp/oracle-mock-check
bash -n oracle_experiment/scripts/run_qwen.slurm
bash -n oracle_experiment/scripts/run_gemma.slurm
bash -n oracle_experiment/scripts/run_deepseek.slurm
```

Mock results are labeled synthetic in the frozen manifest and every report. They are not scientific results and cannot resume into live evaluation. Tests verify original-baseline prompt parity, full raw disclosure, shared initial states, matched local request seeds, checkpoint isolation, no answer-label leakage, retry/resume correctness, token accounting, missing-pair handling, and task-balanced analysis.
