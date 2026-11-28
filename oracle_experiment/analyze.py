"""Task-balanced paired estimates; task-clustered bootstrap; audited token totals."""

from __future__ import annotations
import argparse
from collections import Counter, defaultdict
import csv
from pathlib import Path
import random
from statistics import mean
from .client import digest, read, usage, write
from .protocol import broadcast_from, metrics


def validate_pair(pair, manifest):
    if pair["fingerprint"] != manifest["fingerprint"] or pair["status"] != "complete":
        raise ValueError("Invalid pair fingerprint/status")
    if pair["checkpoint"] is None or pair["rounds_per_branch"] != 2 or pair["decide"]:
        raise ValueError("Incomplete protocol")
    initial = pair["shared_initial"]
    expected_names = [a["agent"] for a in initial["assignments"]]
    packet = broadcast_from(initial["assignments"])
    for arm in ["baseline", "oracle"]:
        branch = pair["branches"][arm]
        if branch["shared_assignments_sha256"] != digest(initial["assignments"]):
            raise ValueError("Fact assignments differ")
        if branch["shared_initial_votes_sha256"] != digest(initial["votes"]):
            raise ValueError("Initial votes differ")
        if len(branch["rounds"]) != 2 or [r["round"] for r in branch["rounds"]] != [1, 2]:
            raise ValueError("Wrong round count")
        for round_ in branch["rounds"]:
            if [m["agent"] for m in round_["messages"]] != expected_names:
                raise ValueError("Missing or reordered discussion messages")
        if branch["broadcast"] != (packet if arm == "oracle" else None):
            raise ValueError("Broadcast does not match assigned raw facts")
    checkpoint = pair["checkpoint"]
    if (
        checkpoint["broadcast_sha256"] != packet["sha256"]
        or checkpoint["retained_in_history"]
        or checkpoint["broadcast_to_peers"]
    ):
        raise ValueError("Checkpoint isolation/packet mismatch")
    for votes in [initial["votes"], checkpoint["votes"]] + [
        pair["branches"][a]["final_votes"] for a in ["baseline", "oracle"]
    ]:
        if [v["agent"] for v in votes] != expected_names or any(
            v["vote"] not in pair["possible_answers"] for v in votes
        ):
            raise ValueError("Invalid or missing agent votes")


def percentile(values, q):
    values = sorted(values)
    position = (len(values) - 1) * q
    lower = int(position)
    upper = min(lower + 1, len(values) - 1)
    return values[lower] + (values[upper] - values[lower]) * (position - lower)


def estimate(task_values):
    if not task_values:
        return None
    values = list(task_values)
    rng = random.Random(20261128)
    draws = [mean(rng.choices(values, k=len(values))) for _ in range(5000)]
    return {"mean": mean(values), "task_clustered_ci95": [percentile(draws, 0.025), percentile(draws, 0.975)]}


def transitions(before, after, answer):
    before = {v["agent"]: v["vote"] for v in before}
    counts = Counter({"wrong_to_right": 0, "right_to_wrong": 0, "right_to_right": 0, "wrong_to_wrong": 0})
    for vote in after:
        left = "right" if before[vote["agent"]] == answer else "wrong"
        right = "right" if vote["vote"] == answer else "wrong"
        counts[f"{left}_to_{right}"] += 1
    return counts


def write_csv(path, rows):
    if not rows:
        return
    with path.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def analyze(output):
    output = Path(output)
    manifest = read(output / "manifest.json")
    planned = {(t, s) for t in manifest["task_ids"] for s in manifest["seeds"]}
    pairs = []
    seen = set()
    for path in sorted((output / "pairs").glob("*/pair.json")):
        pair = read(path)
        validate_pair(pair, manifest)
        key = (int(pair["task_id"]), pair["seed"])
        if key not in planned or key in seen:
            raise ValueError("Unexpected or duplicate pair")
        seen.add(key)
        pairs.append(pair)
    rows = []
    change_counts = defaultdict(Counter)
    for pair in pairs:
        row = {"task_id": int(pair["task_id"]), "seed": pair["seed"]}
        initial = pair["shared_initial"]
        pre_cost = initial["usage"]
        votes = {
            "pre": initial["votes"],
            "checkpoint": pair["checkpoint"]["votes"],
            **{a: pair["branches"][a]["final_votes"] for a in ["baseline", "oracle"]},
        }
        for arm in ["pre", "checkpoint", "baseline", "oracle"]:
            score = metrics(votes[arm], pair["correct_answer"])
            row[f"{arm}_accuracy"] = score["average_accuracy"]
            row[f"{arm}_majority"] = int(score["strict_majority_correct"])
            counts = (
                initial["usage"]
                if arm == "pre"
                else pair["checkpoint"]["usage"]
                if arm == "checkpoint"
                else pair["branches"][arm]["usage_excluding_shared_initial"]
            )
            for token in ["input", "output"]:
                # Comparable standalone arm costs include the initial vote, but NOT the optional diagnostic checkpoint.
                row[f"{arm}_{token}_tokens"] = counts[token] + (pre_cost[token] if arm in ["baseline", "oracle"] else 0)
            row[f"{arm}_total_tokens"] = row[f"{arm}_input_tokens"] + row[f"{arm}_output_tokens"]
        for left, right in [
            ("pre", "baseline"),
            ("pre", "checkpoint"),
            ("checkpoint", "oracle"),
            ("pre", "oracle"),
            ("baseline", "oracle"),
        ]:
            change_counts[f"{left}_to_{right}"].update(transitions(votes[left], votes[right], pair["correct_answer"]))
        rows.append(row)
    grouped = defaultdict(list)
    for row in rows:
        grouped[row["task_id"]].append(row)
    fields = [k for k in rows[0] if k not in ["task_id", "seed"]] if rows else []
    task_rows = [
        {"task_id": task, "paired_runs": len(values), **{k: mean(r[k] for r in values) for k in fields}}
        for task, values in sorted(grouped.items())
    ]
    estimates = {
        arm: {
            metric: estimate([r[f"{arm}_{metric}"] for r in task_rows])
            for metric in ["accuracy", "majority", "input_tokens", "output_tokens", "total_tokens"]
        }
        for arm in ["pre", "checkpoint", "baseline", "oracle"]
    }
    contrasts = {}
    for left, right in [("baseline", "oracle"), ("pre", "checkpoint"), ("checkpoint", "oracle")]:
        result = {}
        for metric in ["accuracy", "majority", "total_tokens"]:
            if left in ["pre", "checkpoint"] and metric == "total_tokens":
                continue  # Stage-only checkpoint cost is not a complete protocol cost.
            deltas = [r[f"{right}_{metric}"] - r[f"{left}_{metric}"] for r in task_rows]
            result[metric] = {
                "delta": estimate(deltas),
                "task_wins": sum(d > 1e-12 for d in deltas),
                "task_losses": sum(d < -1e-12 for d in deltas),
                "task_ties": sum(abs(d) <= 1e-12 for d in deltas),
            }
        contrasts[f"{right}_minus_{left}"] = result
    events = [read(p) for p in (output / "calls").glob("**/attempt-*.json")]
    actual_cost = usage(events)
    actual_cost["total_tokens"] = actual_cost["input"] + actual_cost["output"]
    by_stage = defaultdict(list)
    for event in events:
        by_stage[event["labels"]["stage"]].append(event)
    summary = {
        "mock": manifest["mock"],
        "model": manifest["config"]["model"],
        "planned_pairs": len(planned),
        "complete_pairs": len(pairs),
        "tasks_with_complete_pairs": len(grouped),
        "missing_pair_keys": sorted(planned - seen),
        "complete_pairs_per_task": {t: len(v) for t, v in grouped.items()},
        "all_shared_assignments_and_initial_votes_validated": True,
        "task_balanced_complete_case": estimates,
        "paired_contrasts": contrasts,
        "pooled_individual_vote_transitions": dict(change_counts),
        "all_recorded_attempt_usage_including_incomplete_pairs": actual_cost,
        "recorded_attempt_usage_by_stage": {stage: usage(value) for stage, value in by_stage.items()},
        "attempt_status_counts": dict(Counter(e["status"] for e in events)),
        "length_limited_attempts": sum(e.get("finish_reason") == "length" for e in events),
        "actual_model_counts": dict(Counter(e.get("actual_model", "not_returned") for e in events)),
        "notes": [
            "Primary estimates: mean within task, then mean across tasks. Strict majority requires > half of agents correct.",
            "Complete paired cases only; incomplete runs are not silently counted as wrong. Inspect coverage before interpretation.",
            "Bootstrap resamples whole tasks (5000 draws); seeds/agent votes are not independent task samples.",
            "Oracle vs baseline is the paired intervention contrast. Checkpoint vs pre also changes the voting context; it is a diagnostic.",
            "Oracle vs checkpoint includes discussion history and later generation, not a pure information-only causal effect.",
            "Baseline-to-Oracle vote transitions are cross-arm comparisons, not observed within-agent changes over time.",
            "Standalone branch costs include initial votes; checkpoint costs are incremental diagnostic costs. Actual API usage counts initial calls once.",
            "Unknown-usage attempts may have been billed. Recorded tokens are a lower bound when unknown_usage_attempts > 0.",
            "This is free discussion with raw disclosure, not MAS_ReAct and not a direct replacement for Full Profile.",
        ],
    }
    write(output / "summary.json", summary)
    write_csv(output / "per_pair.csv", rows)
    write_csv(output / "per_task.csv", task_rows)
    lines = [
        f"{'MOCK ONLY — ' if manifest['mock'] else ''}Paired two-round Oracle disclosure experiment",
        f"Complete pairs: {len(pairs)} / {len(planned)}; tasks: {len(grouped)}",
        "",
    ]
    for arm, result in estimates.items():
        if result["accuracy"]:
            lines.append(
                f"{arm}: accuracy={result['accuracy']['mean']:.6f}; majority={result['majority']['mean']:.6f}; tokens/pair={result['total_tokens']['mean']:.1f}"
            )
    lines += [
        "",
        *[f"{name}: {value}" for name, value in contrasts.items()],
        "",
        f"Actual recorded experiment usage (shared pre-votes counted once): {actual_cost}",
        "",
        *summary["notes"],
    ]
    (output / "comparison.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines[:7]), flush=True)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    analyze(parser.parse_args().output_dir)
