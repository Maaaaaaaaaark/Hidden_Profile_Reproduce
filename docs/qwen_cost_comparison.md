# Clean Qwen protocol and token comparison

This experiment reruns three protocols independently on
`Qwen/Qwen3.5-27B-FP8`. It does not reuse the old ablation trajectories, because
those trajectories contain diagnostic checkpoint votes that would inflate the
token cost of some methods.

The three conditions are:

- `a0_free_15`: hidden information, one initial vote, 15 free-discussion
  rounds, and one final vote;
- `full_profile`: every agent receives all facts and votes once, with no
  discussion;
- `author_stage1_stage2`: hidden information, one initial vote, two Stage 1
  Share-and-Dissent exchange rounds, one Stage 2 Decide pass, and one final
  vote.

No diagnostic checkpoint vote or unused ablation branch is executed. All three
conditions use identical task/duplication seeds and the same Qwen sampling
configuration. The output JSONL records exact provider-returned prompt and
completion tokens for every successful trajectory. The tagged calls JSONL also
keeps every API attempt, so failed/retried operational cost remains auditable.

The run is resumable by task, duplication, and condition. Completed results are
skipped after preemption. Failed conditions are retried without overwriting the
previous audit trail.

Use `scripts/run_qwen35_cost_compare.slurm` with `HIDDENBENCH_MODE` set to
`smoke`, `pilot`, or `full`. Results and reports are written under
`runs/cost-compare-qwen35-<mode>/`.
