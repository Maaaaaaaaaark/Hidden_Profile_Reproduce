"""Read-only analysis of saved Gemma trajectories; never used by GPU job scripts."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.stats import wilcoxon

from hiddenbench.metrics import _individual_accuracy, _majority_accuracy

MODEL = "google/gemma-4-E4B-it"
PREFIX = "google_gemma-4-E4B-it"
TRAJECTORIES = ("free", "share", "dissent", "both", "full")
CONDITIONS = {
    "A0": ("free", "ckpt_15"), "A1": ("share", "A1"),
    "A2": ("dissent", "A2"), "A3": ("both", "A3"),
    "A4": ("free", "A4"), "A5": ("share", "A5"),
    "A6": ("dissent", "A6"), "A7": ("both", "A7"),
    "Full pre": ("full", "Y_full"),
}
METRICS = {"average": _individual_accuracy, "majority": _majority_accuracy}
ROUNDS = (2, 3, 5, 10, 15, 20)


def load_inputs(root):
    result_path = root / f"{PREFIX}.jsonl"
    manifest_path = root / f"{PREFIX}.manifest.json"
    manifest = json.loads(manifest_path.read_text())
    if manifest["model"] != MODEL:
        raise ValueError("This script accepts only google/gemma-4-E4B-it")
    expected = {(str(task), dup, trajectory) for task in manifest["task_ids"]
                for dup in range(manifest["duplications"]) for trajectory in TRAJECTORIES}
    saved = {}
    truths = {}
    for line in result_path.read_text().splitlines():
        if not line.strip():
            continue
        run = json.loads(line)  # Do not silently repair or discard malformed records.
        key = (str(run["task_id"]), run["dup"], run["trajectory"])
        if run["model"] != MODEL or key not in expected or key in saved:
            raise ValueError(f"Foreign, unexpected or duplicate result: {key}")
        task = key[0]
        if task in truths and truths[task] != run["correct_answer"]:
            raise ValueError(f"Conflicting reference answer: {task}")
        truths[task] = run["correct_answer"]
        required = [v for t, v in CONDITIONS.values() if t == key[2]]
        if key[2] == "free":
            required += [f"ckpt_{n}" for n in ROUNDS]
        for votes in [run["initial_votes"]] + [run["votes"][v] for v in required]:
            if len(votes) != run["num_agents"] or not votes:
                raise ValueError(f"Incomplete vote set in saved trajectory: {key}")
            if any(v.get("vote") not in run["possible_answers"] for v in votes):
                raise ValueError(f"Invalid vote in saved trajectory: {key}")
        saved[key] = run
    return manifest, expected, saved


def score_conditions(saved):
    scores = {rule: {c: {} for c in CONDITIONS} for rule in METRICS}
    for condition, (trajectory, vote_key) in CONDITIONS.items():
        for (task, dup, kind), run in saved.items():
            if kind != trajectory:
                continue
            for rule, metric in METRICS.items():
                scores[rule][condition][(task, dup)] = {
                    "pre": metric(run["initial_votes"], run["correct_answer"]),
                    "post": metric(run["votes"][vote_key], run["correct_answer"]),
                }
    return scores


def stats(values, rng, n_boot):
    """Descriptive run mean plus inference on equally weighted task means."""
    grouped = {}
    for (task, _dup), value in sorted(values.items()):
        grouped.setdefault(task, []).append(value)
    task_values = np.array([np.mean(v) for v in grouped.values()])
    count = len(task_values)
    low = high = float("nan")
    if count >= 2:
        boot = rng.choice(task_values, size=(n_boot, count), replace=True).mean(axis=1)
        low, high = np.quantile(boot, [0.025, 0.975])
    return {
        "n_runs": len(values), "n_tasks": count,
        "run_mean": float(np.mean(list(values.values()))) if values else float("nan"),
        "task_mean": float(task_values.mean()) if count else float("nan"),
        "task_bootstrap_95_low": float(low), "task_bootstrap_95_high": float(high),
    }, task_values


def compare(left, right, rng, n_boot):
    # Intersect exact task AND duplication IDs before averaging within task.
    common = sorted(left.keys() & right.keys())
    delta = {k: left[k]["post"] - right[k]["post"] for k in common}
    result, task_values = stats(delta, rng, n_boot)
    result.update(n_left=len(left), n_right=len(right),
                  unmatched_left=len(left)-len(common), unmatched_right=len(right)-len(common))
    if len(task_values) < 2:
        p = float("nan")
    elif np.all(task_values == 0):
        p = 1.0
    else:
        p = float(wilcoxon(task_values, zero_method="zsplit", alternative="two-sided").pvalue)
    result["wilcoxon_p"] = p
    return result


def holm(rows):
    # One prespecified family per table and scoring rule. Untestable p-values
    # remain NA but still count toward the family's multiplicity.
    for rule in METRICS:
        group = [r for r in rows if r["rule"] == rule]
        for row in group:
            row["holm_p"] = float("nan")
        ordered = sorted((r for r in group if np.isfinite(r["wilcoxon_p"])),
                         key=lambda r: r["wilcoxon_p"])
        running = 0.0
        for rank, row in enumerate(ordered):
            running = max(running, min(1.0, (len(group)-rank)*row["wilcoxon_p"]))
            row["holm_p"] = running
    return rows


def build_tables(manifest, expected, saved, seed=2026, n_boot=10000):
    rng = np.random.default_rng(seed)
    scores = score_conditions(saved)
    per_condition = len(expected) // len(TRAJECTORIES)
    missing = [{"task_id": t, "dup": d, "trajectory": k} for t, d, k in sorted(expected-saved.keys())]
    coverage = []
    for task in sorted({k[0] for k in expected}):
        for trajectory in TRAJECTORIES:
            n = sum(t == task and k == trajectory for t, _, k in saved)
            coverage.append({"task_id": task, "trajectory": trajectory,
                             "saved": n, "missing": manifest["duplications"]-n})
    summary, pre, curve = [], [], []
    for rule, metric in METRICS.items():
        for condition in CONDITIONS:
            entries = scores[rule][condition]
            row, _ = stats({k: v["post"] for k, v in entries.items()}, rng, n_boot)
            summary.append({"condition": condition, "rule": rule,
                            "expected": per_condition, "missing": per_condition-len(entries), **row})
            row, _ = stats({k: v["pre"] for k, v in entries.items()}, rng, n_boot)
            delta, _ = stats({k: v["post"]-v["pre"] for k, v in entries.items()}, rng, n_boot)
            pre.append({"condition": condition, "rule": rule, **row,
                        "post_minus_pre_run_mean": delta["run_mean"],
                        "post_minus_pre_task_mean": delta["task_mean"],
                        "change_task_95_low": delta["task_bootstrap_95_low"],
                        "change_task_95_high": delta["task_bootstrap_95_high"]})
        for round_number in ROUNDS:
            values = {(t, d): metric(r["votes"][f"ckpt_{round_number}"], r["correct_answer"])
                      for (t, d, kind), r in saved.items() if kind == "free"}
            row, _ = stats(values, rng, n_boot)
            curve.append({"round": round_number, "rule": rule, **row})
    comparisons = {
        "paired_vs_A0": [(f"A{i}", "A0") for i in range(1, 8)],
        "paired_vs_full": [(f"A{i}", "Full pre") for i in range(8)],
        "paired_decide": [(f"A{i+4}", f"A{i}") for i in range(4)],
    }
    tables = {"ablation_summary": summary, "pre_and_change": pre, "round_curve": curve}
    for name, pairs in comparisons.items():
        rows = []
        for rule in METRICS:
            for left, right in pairs:
                rows.append({"left": left, "right": right, "rule": rule,
                             **compare(scores[rule][left], scores[rule][right], rng, n_boot)})
        tables[name] = holm(rows)
    tables.update(coverage_by_task=coverage, missing_trajectories=missing)
    return tables


def display(value):
    if isinstance(value, (float, np.floating)):
        return f"{value:.6f}" if np.isfinite(value) else "NA"
    return str(value).replace("|", "\\|").replace("\n", " ")


def markdown(rows):
    if not rows:
        return "No rows."
    columns = list(rows[0])
    return "\n".join([
        "| " + " | ".join(columns) + " |",
        "| " + " | ".join("---" for _ in columns) + " |",
        *["| " + " | ".join(display(r[c]) for c in columns) + " |" for r in rows],
    ])


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", required=True, type=Path, help="Existing Gemma run directory")
    parser.add_argument("--bootstrap-samples", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args(argv)
    if args.bootstrap_samples < 2:
        parser.error("--bootstrap-samples must be at least 2")
    manifest, expected, saved = load_inputs(args.output_dir)
    tables = build_tables(manifest, expected, saved, args.seed, args.bootstrap_samples)
    destination = args.output_dir / "gemma_partial_analysis"
    destination.mkdir(exist_ok=True)
    for name, rows in tables.items():
        with (destination / f"{name}.csv").open("w", newline="", encoding="utf-8") as f:
            if rows:
                writer = csv.DictWriter(f, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
            elif name == "missing_trajectories":
                f.write("task_id,dup,trajectory\n")
    sources = [args.output_dir / f"{PREFIX}{suffix}" for suffix in (".jsonl", ".manifest.json")]
    metadata = {"model": MODEL, "expected_trajectories": len(expected), "saved_trajectories": len(saved),
                "missing_trajectories": len(expected)-len(saved), "seed": args.seed,
                "bootstrap_samples": args.bootstrap_samples,
                "analysis_script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                "source_sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sources}}
    (destination / "metadata.json").write_text(json.dumps(metadata, indent=2)+"\n")
    introduction = f"""# Gemma partial-result ablation analysis

Saved trajectories: {len(saved)} / {len(expected)}. Missing: {len(expected)-len(saved)}.

This is an exploratory, success-conditioned analysis, not a complete-run report.
Missing trajectories are neither imputed nor counted as incorrect. Missingness can
be selective; intervals and p-values do not correct this selection bias.
Historical failure attempts are not counted as distinct missing trajectories.

- average: fraction of agents voting for the reference answer in a trajectory.
- majority: 1 only when strictly more than half the agents vote for that answer;
  ties and pluralities without a strict correct majority score 0.
- Summary run_mean weights saved task/duplication records equally. task_mean
  averages within each observed task, then weights tasks equally. These may differ.
- Every 95% interval is a percentile bootstrap of observed task means (whole-task
  clusters, {args.bootstrap_samples} resamples, seed {args.seed}); it belongs to task_mean,
  not run_mean. Fewer than two observed tasks gives NA for intervals and tests.
- Comparisons first intersect exact (task_id, dup) keys, then compute left minus
  right on those pairs. They use pair-specific intersections, not one universal
  complete-case subset. n_runs is the number of matched pairs; n_tasks is the
  number of matched tasks. Unmatched counts are shown for both sides.
- Wilcoxon tests are two-sided tests of paired task-mean differences, not tests on
  independent duplications. Holm correction is separate for each scoring rule
  and family: seven vs-A0 comparisons, eight vs-Full comparisons, four Decide
  comparisons. No correction across these families; treat all inference as exploratory.
- Pre and change uses each condition's saved trajectories. Exchange conditions can
  have different initial prompts, so their pre scores need not be equal.
- Round curves use the same saved free trajectories at all six checkpoints.
- Paired Decide comparisons: free uses a 15-round prefix; others use two rounds.
  A0/A4 etc. share trajectory availability; missing counts are not independent
  per-stage failure counts. A late failure may discard earlier valid votes.

## Condition definitions

A0: free discussion at round 15. A1: share. A2: dissent. A3: share + dissent.
A4–A7: corresponding prefixes followed by Decide. Full pre: all facts, initial vote.

Input files are unchanged. Detailed coverage and missing keys are in the CSV files.
"""
    sections = [(name, rows) for name, rows in tables.items()
                if name not in ("coverage_by_task", "missing_trajectories")]
    report = introduction + "\n\n" + "\n\n".join(f"## {name}\n\n{markdown(rows)}" for name, rows in sections)
    path = destination / "ablation_analysis.md"
    path.write_text(report+"\n", encoding="utf-8")
    print(f"Saved: {len(saved)}/{len(expected)} trajectories; missing: {len(expected)-len(saved)}")
    print(f"Report: {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
