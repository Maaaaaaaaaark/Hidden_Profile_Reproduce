from __future__ import annotations

import argparse
import json
import random
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean


CONDITIONS = ("a0_free_15", "full_profile", "author_stage1_stage2")


def score(votes, answer):
    values = [vote["vote"] for vote in votes]
    average = sum(value == answer for value in values) / len(values)
    counts = Counter(values)
    majority = False
    if counts:
        candidate, count = counts.most_common(1)[0]
        majority = count > len(values) / 2 and candidate == answer
    return average, int(majority)


def interval(values):
    ordered = sorted(values)
    return ordered[int(0.025 * len(ordered))], ordered[int(0.975 * len(ordered))]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--bootstrap-samples", type=int, default=20000)
    args = parser.parse_args()

    manifests = list(args.output_dir.glob("*.manifest.json"))
    results = [path for path in args.output_dir.glob("*.jsonl")
               if path.name != "failures.jsonl" and not path.name.endswith(".calls.jsonl")]
    if len(manifests) != 1 or len(results) != 1:
        raise ValueError("Expected exactly one manifest and one result JSONL")
    manifest = json.loads(manifests[0].read_text())
    rows = [json.loads(line) for line in results[0].read_text().splitlines() if line.strip()]
    expected = {(str(task), dup, condition)
                for task in manifest["task_ids"]
                for dup in range(manifest["duplications"])
                for condition in CONDITIONS}
    found = [(str(row["task_id"]), row["dup"], row["condition"]) for row in rows]
    if len(found) != len(set(found)) or set(found) != expected:
        raise ValueError(
            f"Incomplete/duplicate results: expected={len(expected)} unique={len(set(found))}"
        )

    grouped = defaultdict(list)
    for row in rows:
        average, majority = score(row["final_votes"], row["correct_answer"])
        if abs(average - row["metrics"]["average_accuracy"]) > 1e-12:
            raise ValueError("Stored and recomputed accuracy differ")
        grouped[row["condition"]].append({
            "task": str(row["task_id"]),
            "dup": row["dup"],
            "average": average,
            "majority": majority,
            "prompt": row["usage"]["prompt_tokens"],
            "completion": row["usage"]["completion_tokens"],
            "total": row["usage"]["total_tokens"],
            "calls": row["usage"]["api_attempts"],
        })

    rng = random.Random(20261112)
    report = {"model": manifest["model"], "conditions": {}}
    for condition in CONDITIONS:
        values = grouped[condition]
        by_task = defaultdict(list)
        for row in values:
            by_task[row["task"]].append(row)
        task_means = []
        for task, task_rows in sorted(by_task.items()):
            task_means.append({
                "task": task,
                **{field: mean(row[field] for row in task_rows)
                   for field in ("average", "majority", "prompt", "completion", "total", "calls")},
            })
        bootstrap = defaultdict(list)
        for _ in range(args.bootstrap_samples):
            sample = [rng.choice(task_means) for _ in task_means]
            for field in ("average", "majority", "prompt", "completion", "total"):
                bootstrap[field].append(mean(row[field] for row in sample))
        report["conditions"][condition] = {
            "runs": len(values),
            "tasks": len(task_means),
            "accuracy_run_mean": mean(row["average"] for row in values),
            "accuracy_task_mean": mean(row["average"] for row in task_means),
            "accuracy_task_95_ci": interval(bootstrap["average"]),
            "majority_run_mean": mean(row["majority"] for row in values),
            "majority_task_mean": mean(row["majority"] for row in task_means),
            "majority_task_95_ci": interval(bootstrap["majority"]),
            "prompt_tokens_total": sum(row["prompt"] for row in values),
            "completion_tokens_total": sum(row["completion"] for row in values),
            "tokens_total": sum(row["total"] for row in values),
            "prompt_tokens_per_run": mean(row["prompt"] for row in values),
            "completion_tokens_per_run": mean(row["completion"] for row in values),
            "tokens_per_run": mean(row["total"] for row in values),
            "tokens_per_run_task_95_ci": interval(bootstrap["total"]),
            "api_attempts_total": sum(row["calls"] for row in values),
            "api_attempts_per_run": mean(row["calls"] for row in values),
        }

    audit_paths = list(args.output_dir.glob("*.calls.jsonl"))
    operational = defaultdict(lambda: {"prompt": 0, "completion": 0, "attempts": 0})
    if len(audit_paths) == 1:
        for line in audit_paths[0].read_text().splitlines():
            if not line.strip():
                continue
            event = json.loads(line)
            condition = event.get("condition")
            if condition not in CONDITIONS:
                continue
            usage = event.get("usage") or {}
            operational[condition]["prompt"] += int(usage.get("prompt_tokens", 0) or 0)
            operational[condition]["completion"] += int(usage.get("completion_tokens", 0) or 0)
            operational[condition]["attempts"] += 1
    report["recorded_operational_usage"] = {
        condition: {
            **values,
            "total": values["prompt"] + values["completion"],
        }
        for condition, values in operational.items()
    }
    (args.output_dir / "cost_comparison.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n"
    )

    lines = [
        "# Qwen clean protocol cost comparison",
        "",
        f"Model: {manifest['model']}",
        f"Runs per condition: {len(rows) // len(CONDITIONS)}",
        "",
        "| condition | avg acc | majority acc | input total | output total | total tokens | input/run | output/run | total/run | calls/run |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for condition in CONDITIONS:
        row = report["conditions"][condition]
        lines.append(
            f"| {condition} | {row['accuracy_task_mean']:.6f} | "
            f"{row['majority_task_mean']:.6f} | {row['prompt_tokens_total']} | "
            f"{row['completion_tokens_total']} | {row['tokens_total']} | "
            f"{row['prompt_tokens_per_run']:.1f} | {row['completion_tokens_per_run']:.1f} | "
            f"{row['tokens_per_run']:.1f} | {row['api_attempts_per_run']:.2f} |"
        )
    lines += ["", "Task-clustered 95% intervals:"]
    for condition in CONDITIONS:
        row = report["conditions"][condition]
        lines.append(
            f"- {condition}: accuracy {row['accuracy_task_mean']:.6f} "
            f"[{row['accuracy_task_95_ci'][0]:.6f}, {row['accuracy_task_95_ci'][1]:.6f}]; "
            f"majority {row['majority_task_mean']:.6f} "
            f"[{row['majority_task_95_ci'][0]:.6f}, {row['majority_task_95_ci'][1]:.6f}]"
        )
    lines += [
        "",
        "`tokens_total` counts calls belonging to completed protocol trajectories. "
        "The JSON report separately records all tagged calls in the audit log, including failed attempts.",
    ]
    if report["recorded_operational_usage"]:
        lines += ["", "All recorded API usage, including failed/retried trajectories:"]
        for condition in CONDITIONS:
            usage = report["recorded_operational_usage"].get(condition)
            if usage:
                lines.append(
                    f"- {condition}: input={usage['prompt']}, output={usage['completion']}, "
                    f"total={usage['total']}, API attempts={usage['attempts']}"
                )
    markdown = "\n".join(lines) + "\n"
    (args.output_dir / "cost_comparison.md").write_text(markdown)
    print(markdown)


if __name__ == "__main__":
    main()
