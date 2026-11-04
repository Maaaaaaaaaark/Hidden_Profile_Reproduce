# Analyze incomplete Gemma results

Use `scripts/analyze_gemma_partial.py` only for `google/gemma-4-E4B-it`.
This script does not change the original analysis script, GPU launch scripts,
prompts, sampling, parsing or raw results. Qwen continues using
`scripts/analyze_ablation.py` automatically.

On the cluster, after the Gemma job has stopped:

```bash
cd /common/home/users/y/yh.liang.2026/Project/HiddenBench_ICML
module load Python/3.11.11-GCCcore-13.3.0
.cluster_bundle/venv/bin/python scripts/analyze_gemma_partial.py \
  --output-dir runs/ablation-gemma4-e4b-full
```

No GPU or API calls are needed. It uses the existing analysis dependencies
(numpy/scipy). Output goes into the separate subdirectory:

`runs/ablation-gemma4-e4b-full/gemma_partial_analysis/`

Read `ablation_analysis.md`. CSV tables contain:

- `ablation_summary`: A0–A7 and Full pre, success/missing counts, accuracy and CI.
- `pre_and_change`: initial scores and post-minus-pre differences on saved runs.
- `paired_vs_A0`: seven matched comparisons to baseline.
- `paired_vs_full`: eight matched differences to Full pre.
- `paired_decide`: A4−A0, A5−A1, A6−A2, A7−A3.
- `round_curve`: rounds 2, 3, 5, 10, 15 and 20 on saved free trajectories.
- `coverage_by_task` and `missing_trajectories`: per-task coverage and exact missing keys.
- `metadata.json`: input/script hashes, counts and bootstrap configuration.

## Interpretation

All inference is exploratory and conditioned on successful trajectories. Missing
trajectories are not incorrect answers and are not filled in. Missingness can
bias results, and complete-case pairing does not remove that bias.

`run_mean` weights saved repetitions equally. `task_mean` first averages within
each observed task and then weights tasks equally. The bootstrap CI belongs to
`task_mean`: resample whole observed task means 10,000 times with seed 2026.
It does not describe the accuracy on missing tasks or records. Fewer than two
tasks gives NA for confidence intervals and tests.

Pairing intersects both task ID and duplication ID separately for each comparison.
For comparisons, `n_runs` counts matched pairs, and mean/CI values describe
**left minus right**. `n_left`, `n_right` and unmatched counts show exclusions.
Different comparison rows can use different subsets. Wilcoxon operates on
paired task-mean differences (two-sided); Holm corrections are separate per
scoring rule and table (7 vs baseline, 8 vs Full, 4 Decide tests). There is no
claim of family-wise correction across all report tables.

The same source trajectory supplies A0/A4, A1/A5, A2/A6 or A3/A7. Their missing
counts are coupled, not separate stage failure rates. The free-trajectory subset
can also be selected by failures after round 15, because a late failure discards
the whole trajectory. Historical failure attempts are not unique missing runs.

The script requires the original manifest, reads only the exact Gemma result
filename, and rejects duplicates, unexpected keys, incomplete saved vote sets
or corrupt JSON. It never repairs or deletes original records. Rerunning updates
only files in `gemma_partial_analysis/`.
