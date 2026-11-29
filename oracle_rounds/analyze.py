"""Matched Oracle round curves, transitions and standalone versus incremental token costs."""

import argparse
from collections import defaultdict, Counter
from pathlib import Path
from statistics import mean

from oracle_experiment.client import digest, read, write, usage
from oracle_experiment.protocol import metrics
from oracle_experiment.analyze import estimate, transitions, write_csv

ROUNDS = (0, 2, 3, 5, 10, 15)


def analyze(output):
    output = Path(output)
    manifest = read(output / "manifest.json")
    rows, completed = [], set()
    transitions_by_pair = defaultdict(Counter)
    planned = manifest["source_bundle_hashes"]
    for path in sorted((output / "pairs").glob("*/result.json")):
        result = read(path)
        pair_id = path.parent.name
        if pair_id not in planned or result["fingerprint"] != manifest["fingerprint"] or result["status"] != "complete":
            raise ValueError("Invalid continuation result fingerprint/status/key")
        bundle = read(path.parent / "source_snapshot.json")["data"]
        if digest(bundle) != planned[pair_id] or result["source_bundle_sha256"] != digest(bundle):
            raise ValueError("Source snapshot hash mismatch")
        pair = bundle["pair"]
        if (result["task_id"], result["seed"]) != (pair["task_id"], pair["seed"]):
            raise ValueError("Task/seed mismatch")
        if [r["round"] for r in result["rounds"]] != list(range(3, 16)) or set(result["checkpoints"]) != {
            "3",
            "5",
            "10",
            "15",
        }:
            raise ValueError("Missing continuation rounds or checkpoints")
        votes = {0: pair["checkpoint"]["votes"], 2: pair["branches"]["oracle"]["final_votes"]}
        names = list(pair["shared_initial"]["histories"])
        for round_ in (3, 5, 10, 15):
            point = result["checkpoints"][str(round_)]
            if point["retained_in_history"] or point["broadcast_to_peers"]:
                raise ValueError("Checkpoint contamination")
            votes[round_] = point["votes"]
        pre = pair["shared_initial"]["usage"]
        source2 = pair["branches"]["oracle"]["usage_excluding_shared_initial"]
        final2 = bundle["round2_final_usage"]
        for round_ in ROUNDS:
            if [v["agent"] for v in votes[round_]] != names or any(
                v["vote"] not in pair["possible_answers"] for v in votes[round_]
            ):
                raise ValueError("Missing or invalid agent votes")
            score = metrics(votes[round_], pair["correct_answer"])
            tokens = {}
            for key in ["input", "output", "unknown_usage_attempts"]:
                if round_ == 0:
                    value = pre[key] + pair["checkpoint"]["usage"][key]
                elif round_ == 2:
                    value = pre[key] + source2[key]
                else:
                    value = pre[key] + source2[key] - final2[key]
                    value += sum(r["usage"][key] for r in result["rounds"] if r["round"] <= round_)
                    value += result["checkpoints"][str(round_)]["usage"][key]
                if value < 0:
                    raise ValueError("Invalid source usage subtraction")
                tokens[key] = value
            rows.append(
                {
                    "task_id": int(pair["task_id"]),
                    "seed": pair["seed"],
                    "round": round_,
                    "accuracy": score["average_accuracy"],
                    "majority": int(score["strict_majority_correct"]),
                    "input_tokens": tokens["input"],
                    "output_tokens": tokens["output"],
                    "total_tokens": tokens["input"] + tokens["output"],
                    "unknown_usage_attempts": tokens["unknown_usage_attempts"],
                }
            )
        for left, right in zip(ROUNDS, ROUNDS[1:]):
            transitions_by_pair[f"{left}_to_{right}"].update(
                transitions(votes[left], votes[right], pair["correct_answer"])
            )
        completed.add(pair_id)
    grouped = defaultdict(list)
    for row in rows:
        grouped[(row["round"], row["task_id"])].append(row)
    fields = ["accuracy", "majority", "input_tokens", "output_tokens", "total_tokens", "unknown_usage_attempts"]
    task_rows = [
        {
            "round": round_,
            "task_id": task,
            "paired_runs": len(values),
            **{key: mean(v[key] for v in values) for key in fields},
        }
        for (round_, task), values in sorted(grouped.items())
    ]
    curve = {
        str(round_): {key: estimate([r[key] for r in task_rows if r["round"] == round_]) for key in fields}
        for round_ in ROUNDS
    }
    comparisons = {}
    task_map = {(r["round"], r["task_id"]): r for r in task_rows}
    task_ids = sorted({r["task_id"] for r in task_rows})
    contrasts = list(zip(ROUNDS, ROUNDS[1:])) + [(2, r) for r in [5, 10, 15]]
    for left, right in contrasts:
        results = {}
        for field in ["accuracy", "majority", "total_tokens"]:
            values = [task_map[(right, t)][field] - task_map[(left, t)][field] for t in task_ids]
            results[field] = {
                "delta": estimate(values),
                "task_wins": sum(v > 1e-12 for v in values),
                "task_losses": sum(v < -1e-12 for v in values),
                "task_ties": sum(abs(v) <= 1e-12 for v in values),
            }
        comparisons[f"round_{right}_minus_{left}"] = results
    # Stream attempt accounting to avoid loading all long-context requests into memory.
    actual = {"input": 0, "output": 0, "unknown_usage_attempts": 0, "attempts": 0}
    statuses, phases = Counter(), defaultdict(lambda: Counter())
    length_limited = 0
    for path in (output / "calls").glob("**/attempt-*.json"):
        event = read(path)
        counts = usage([event])
        for key, value in counts.items():
            actual[key] += value
            phases[event["labels"]["stage"]][key] += value
        statuses[event["status"]] += 1
        length_limited += event.get("finish_reason") == "length"
    actual["total_tokens"] = actual["input"] + actual["output"]
    summary = {
        "mock": manifest["mock"],
        "preset": manifest["preset"],
        "planned_pairs": len(planned),
        "complete_pairs": len(completed),
        "missing_pair_ids": sorted(set(planned) - completed),
        "tasks_with_complete_pairs": len(task_ids),
        "task_balanced_matched_round_curve": curve,
        "paired_comparisons": comparisons,
        "pooled_vote_transitions": dict(transitions_by_pair),
        "actual_additional_usage_including_retries_and_incomplete_pairs": actual,
        "actual_additional_usage_by_phase": dict(phases),
        "attempt_status_counts": dict(statuses),
        "length_limited_attempts": length_limited,
        "notes": [
            "Every point in the primary curve uses the SAME completed task/seed cohort. Missing late runs are excluded at all points.",
            "Round 0 is broadcast followed by immediate private voting. Round 2 is reused, not regenerated.",
            "No votes or vote rationales enter continued discussion. Later snapshots contain no future messages.",
            "Standalone cost at round R = initial votes + discussion through R + ONLY the vote at R; other diagnostic votes are excluded.",
            "Actual additional cost includes every new discussion and checkpoint call once, including recorded retries/incomplete runs; source spending is excluded.",
            "Unknown-usage requests may have been billed; known totals are a lower bound when present.",
            "Task-clustered intervals resample tasks, not seeds or agents. Contrasts are exploratory and not multiplicity adjusted.",
            "Ordinary discussion is NOT extended here. Historical free-discussion scores are not automatically a matched control.",
            "No context truncation or summarization is introduced. Exceeding model context limits must be resolved explicitly.",
        ],
    }
    write(output / "summary.json", summary)
    write_csv(output / "per_pair_round.csv", rows)
    write_csv(output / "per_task_round.csv", task_rows)
    curve_rows = [
        {"round": r, **{key: curve[str(r)][key]["mean"] if curve[str(r)][key] else None for key in fields}}
        for r in ROUNDS
    ]
    write_csv(output / "round_curve.csv", curve_rows)
    lines = [
        f"{'MOCK ONLY: ' if manifest['mock'] else ''}Oracle continuation, matched complete cohort",
        f"Complete pairs: {len(completed)} / {len(planned)}; tasks: {len(task_ids)}",
        "round | average accuracy | strict majority | input/run | output/run | total/run",
    ]
    for row in curve_rows:
        if row["accuracy"] is not None:
            lines.append(
                f"{row['round']:>5} | {row['accuracy']:.6f} | {row['majority']:.6f} | {row['input_tokens']:.1f} | {row['output_tokens']:.1f} | {row['total_tokens']:.1f}"
            )
    (output / "comparison.txt").write_text(
        "\n".join(lines + ["", *[f"{k}: {v}" for k, v in comparisons.items()], "", *summary["notes"]]) + "\n"
    )
    print("\n".join(lines), flush=True)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    analyze(parser.parse_args().output_dir)
