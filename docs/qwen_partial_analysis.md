# Qwen partial-result ablation report

This separate script is for `Qwen/Qwen3.5-27B-FP8` results with missing trajectories.
It uses the same analysis rules as the Gemma partial-results script. It changes
neither the original strict analysis script nor any inference or voting code.
Run it manually after the GPU job has stopped. No GPU or API calls are needed.

```bash
cd /common/home/users/y/yh.liang.2026/Project/HiddenBench_ICML
module load Python/3.11.11-GCCcore-13.3.0
.cluster_bundle/venv/bin/python scripts/analyze_qwen_partial.py \
  --output-dir runs/ablation-qwen35-27b-fp8-full
```

Report:
`runs/ablation-qwen35-27b-fp8-full/qwen_partial_analysis/ablation_analysis.md`

CSV files in the same subdirectory provide A0–A7/Full pre scores, pre scores and
changes, paired comparisons to A0 and Full pre, paired Decide effects, round
curves, per-task coverage and exact missing keys. Metadata includes input/script
hashes and bootstrap settings. Original results and existing reports are preserved.

Current reported status is 3248/3250 saved trajectories, with task 59, duplication
5 missing for `free` and `share`. Thus A0/A4 and A1/A5 each have 649 observations;
A2/A6, A3/A7 and Full pre have 650. Counts are always computed from files, never
hardcoded into the analysis. Historical failure attempts are not distinct missing
trajectories, and failures are not scored as wrong answers.

`run_mean` averages saved repetitions equally. `task_mean` averages within each
observed task then weights tasks equally. The 95% percentile bootstrap intervals
belong to task_mean, using whole-task means, 10,000 resamples and seed 2026.
Each contrast intersects exact task/duplication keys before computing left minus
right. Wilcoxon uses paired task-mean differences. Holm correction is separate
for each scoring rule and family: seven vs-A0, eight vs-Full and four Decide
comparisons. All inference is exploratory; success-conditioned samples and their
confidence intervals do not remove selection bias from missing trajectories.

The ordinary job still calls `scripts/analyze_ablation.py`, which requires a
complete run. This manual report does not change a failed Slurm job to completed.
Do not rerun trajectories just to force the strict validator to pass.
