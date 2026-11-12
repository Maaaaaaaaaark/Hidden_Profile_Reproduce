from __future__ import annotations

import json
import os
import random
import re
import traceback
import uuid
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict
from pathlib import Path
from typing import Any, Callable

from hiddenbench.ablation import DECIDE, EXCHANGE_BOTH, _initial_votes, fork_agents
from hiddenbench.benchmark import BenchmarkTask
from hiddenbench.jsonl import repair_incomplete_tail
from hiddenbench.models import ModelClient, capture_usage
from hiddenbench.prompts import PromptSet, load_prompts
from hiddenbench.simulator import (
    Profile,
    _scenario_seed,
    collect_final_votes,
    collect_initial_votes,
    instantiate_agents,
    speak_round,
)


CONDITIONS = ("a0_free_15", "full_profile", "author_stage1_stage2")


def _score(votes: list[dict[str, Any]], answer: str) -> dict[str, Any]:
    values = [vote["vote"] for vote in votes]
    correct = sum(value == answer for value in values)
    counts = Counter(values)
    winner = None
    if counts:
        candidate, count = counts.most_common(1)[0]
        if count > len(values) / 2:
            winner = candidate
    return {
        "average_accuracy": correct / len(values) if values else 0.0,
        "strict_majority_vote": winner,
        "strict_majority_correct": winner == answer,
        "vote_counts": dict(counts),
    }


def _usage(events: list[dict[str, Any]]) -> dict[str, Any]:
    prompt = completion = 0
    finish_reasons: Counter[str | None] = Counter()
    statuses: Counter[str | None] = Counter()
    for event in events:
        statuses[event.get("status")] += 1
        finish_reasons[event.get("finish_reason")] += 1
        usage = event.get("usage") or {}
        prompt += int(usage.get("prompt_tokens", 0) or 0)
        completion += int(usage.get("completion_tokens", 0) or 0)
    return {
        "prompt_tokens": prompt,
        "completion_tokens": completion,
        "total_tokens": prompt + completion,
        "api_attempts": len(events),
        "statuses": {str(key): value for key, value in statuses.items()},
        "finish_reasons": {str(key): value for key, value in finish_reasons.items()},
    }


def run_cost_trajectory(
    task: BenchmarkTask,
    model_client: ModelClient,
    duplication_index: int,
    seed: int,
    condition: str,
    prompt_set: PromptSet | None = None,
) -> dict[str, Any]:
    if condition not in CONDITIONS:
        raise ValueError(f"Unknown cost-comparison condition: {condition}")
    prompts = prompt_set or load_prompts()

    if condition == "full_profile":
        votes, assignments = collect_initial_votes(
            task, model_client, Profile.FULL, prompts, seed=seed
        )
        rounds: list[dict[str, Any]] = []
        initial_votes = None
    else:
        extra = EXCHANGE_BOTH if condition == "author_stage1_stage2" else ""
        agents, assignments = instantiate_agents(
            task,
            model_client,
            Profile.HIDDEN,
            prompts,
            random.Random(seed),
            extra_prompt=extra,
            special_agent_ratio=1.0,
        )
        initial_votes = _initial_votes(agents, task, prompts)
        rounds = []

        if condition == "a0_free_15":
            messages = []
            for round_index in range(15):
                messages = speak_round(agents, round_index, initial_votes, prompts, "")
                rounds.append({"round": round_index + 1, "stage": "free", "messages": messages})
            votes = collect_final_votes(agents, prompts, task.possible_answers, messages)
        else:
            messages = []
            for round_index in range(2):
                messages = speak_round(agents, round_index, initial_votes, prompts, EXCHANGE_BOTH)
                rounds.append({"round": round_index + 1, "stage": "exchange", "messages": messages})
            decide_agents = fork_agents(agents)
            decide_messages = speak_round(decide_agents, 2, initial_votes, prompts, DECIDE)
            rounds.append({"round": 3, "stage": "decide", "messages": decide_messages})
            votes = collect_final_votes(decide_agents, prompts, task.possible_answers, decide_messages)

    return {
        "model": model_client.model_name,
        "task_id": task.id,
        "scenario": task.name,
        "dup": duplication_index,
        "seed": seed,
        "condition": condition,
        "num_agents": len(task.hidden_information),
        "correct_answer": task.correct_answer,
        "possible_answers": list(task.possible_answers),
        "fact_assignments": assignments,
        "initial_votes": initial_votes,
        "rounds": rounds,
        "final_votes": votes,
        "metrics": _score(votes, task.correct_answer),
    }


def _atomic_append(path: Path, value: dict[str, Any]) -> None:
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(value, ensure_ascii=False) + "\n")
        handle.flush()
        os.fsync(handle.fileno())


def _completed(path: Path) -> set[tuple[str, int, str]]:
    repair_incomplete_tail(path)
    if not path.exists():
        return set()
    keys = set()
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            row = json.loads(line)
            keys.add((str(row["task_id"]), row["dup"], row["condition"]))
    return keys


def run_cost_comparison(
    benchmark: list[BenchmarkTask],
    model_client: ModelClient,
    output_dir: str | Path,
    *,
    duplications: int = 10,
    seed: int | None = None,
    max_workers: int = 1,
    task_ids: set[str] | None = None,
    progress_callback: Callable[[int, int, tuple[str, int, str]], None] | None = None,
) -> None:
    prompts = load_prompts()
    root = Path(output_dir)
    root.mkdir(parents=True, exist_ok=True)
    safe_model = re.sub(r"[^A-Za-z0-9_.-]", "_", model_client.model_name)
    result_path = root / f"{safe_model}.jsonl"
    failure_path = root / "failures.jsonl"
    manifest_path = root / f"{safe_model}.manifest.json"
    selected = [
        (task_index, task)
        for task_index, task in enumerate(benchmark)
        if task_ids is None or str(task.id) in task_ids
    ]
    if not selected:
        raise ValueError("No selected tasks")
    configuration = {
        "schema_version": 1,
        "model": model_client.model_name,
        "seed": seed,
        "duplications": duplications,
        "task_ids": sorted(str(task.id) for _, task in selected),
        "conditions": list(CONDITIONS),
        "protocol": {
            "a0_free_15": "initial vote + 15 free-discussion rounds + final vote",
            "full_profile": "all facts + one independent vote; no discussion",
            "author_stage1_stage2": (
                "initial vote + two Share-and-Dissent Exchange rounds + one Decide pass + final vote"
            ),
            "diagnostic_branch_votes_included": False,
        },
        "prompts": asdict(prompts),
        "api": getattr(model_client, "run_configuration", {}),
    }
    if manifest_path.exists():
        if json.loads(manifest_path.read_text()) != configuration:
            raise ValueError("Resume configuration changed. Use a new output directory")
    elif result_path.exists():
        raise ValueError("Existing results have no matching manifest; use a new output directory")
    else:
        manifest_path.write_text(json.dumps(configuration, indent=2, ensure_ascii=False) + "\n")

    done = _completed(result_path)
    repair_incomplete_tail(failure_path)
    jobs = [
        (index, dup, task, condition)
        for index, task in selected
        for dup in range(duplications)
        for condition in CONDITIONS
        if (str(task.id), dup, condition) not in done
    ]
    print(f"Resume: {len(done)} saved comparisons; {len(jobs)} remaining", flush=True)

    def run_job(job):
        task_index, dup, task, condition = job
        job_seed = _scenario_seed(seed, task_index, dup)
        key = (str(task.id), dup, condition)
        attempt_id = uuid.uuid4().hex
        try:
            with capture_usage(
                task_id=str(task.id), dup=dup, condition=condition,
                run_attempt_id=attempt_id,
            ) as tracker:
                result = run_cost_trajectory(
                    task, model_client, dup, job_seed, condition, prompts
                )
            result["run_attempt_id"] = attempt_id
            result["usage"] = _usage(tracker["events"])
            return key, result, None
        except Exception:
            return key, None, traceback.format_exc()

    failures = []

    def save(key, result, failure):
        if failure is None:
            _atomic_append(result_path, result)
        else:
            failures.append(key)
            _atomic_append(failure_path, {"key": key, "traceback": failure})

    if max_workers <= 1:
        for completed, job in enumerate(jobs, 1):
            key, result, failure = run_job(job)
            save(key, result, failure)
            if progress_callback:
                progress_callback(completed, len(jobs), key)
    else:
        completed = 0
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            futures = [executor.submit(run_job, job) for job in jobs]
            for future in as_completed(futures):
                key, result, failure = future.result()
                save(key, result, failure)
                completed += 1
                if progress_callback:
                    progress_callback(completed, len(jobs), key)
    if failures:
        raise RuntimeError(
            f"{len(failures)} cost-comparison trajectories failed; resume the same command"
        )
