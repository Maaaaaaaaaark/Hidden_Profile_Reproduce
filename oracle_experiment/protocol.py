"""Two-round paired free discussion, with an isolated post-broadcast checkpoint."""

from __future__ import annotations
import copy
import random
from pathlib import Path
from hiddenbench.simulator import Profile, instantiate_agents
from hiddenbench.prompts import render_prompt
from .client import digest, read, write


def initial_prefix(vote):
    return f"Your initial vote was: {vote['vote']}\nYour initial rationale was: {vote['rationale']}\n\n"


def broadcast_from(assignments):
    entries = [{"source_agent": a["agent"], "facts": list(a["assigned_hidden_information"])} for a in assignments]
    text = "Additional information originally supplied to participants:\n\n" + "\n\n".join(
        "Information originally provided to " + e["source_agent"] + ":\n" + "\n".join(e["facts"]) for e in entries
    )
    return {
        "entries": entries,
        "text": text,
        "sha256": digest(entries),
        "origin": "program_copied_assigned_hidden_information",
        "selection": "all_assigned_private_facts_verbatim",
    }


def metrics(votes, answer):
    correct = sum(v["vote"] == answer for v in votes)
    return {
        "average_accuracy": correct / len(votes),
        "strict_majority_correct": correct > len(votes) / 2,
        "correct_votes": correct,
        "agent_votes": len(votes),
    }


def cost(results):
    return {
        key: sum(r["usage"][key] for r in results) for key in ["input", "output", "unknown_usage_attempts", "attempts"]
    }


def run_pair(task, seed, recorder, prompts, output, checkpoint=True):
    pair_id = f"task-{int(task.id):03d}-seed-{seed}"
    folder = Path(output) / "pairs" / pair_id
    folder.mkdir(parents=True, exist_ok=True)
    identity = digest({"task": task.to_dict(), "seed": seed, "fingerprint": recorder.fingerprint})

    def cached(name, build):
        path = folder / (name + ".json")
        if path.exists():
            value = read(path)
            if value["identity"] != identity:
                raise ValueError("Pair cache identity changed")
            return value["data"]
        value = build()
        write(path, {"identity": identity, "data": value})
        return value

    def generate(stage, agent, messages, round_number=0, vote=False):
        # Baseline and Oracle use the same request seed at homologous discussion/final calls.
        # Checkpoint has its own namespace and never advances a shared local RNG.
        phase = (
            "discussion"
            if stage in ["baseline", "oracle"] and not vote
            else "final"
            if stage in ["baseline", "oracle"]
            else stage
        )
        return recorder.generate(
            f"{pair_id}/{stage}/r{round_number}-{agent.replace(' ', '-')}",
            messages,
            [str(task.id), seed, phase, round_number, agent],
            {"task_id": task.id, "seed": seed, "stage": stage, "agent": agent, "round": round_number},
            task.possible_answers if vote else None,
        )

    def build_initial():
        agents, assignments = instantiate_agents(
            task, None, Profile.HIDDEN, prompts, random.Random(seed), extra_prompt="", special_agent_ratio=1.0
        )
        histories = {a.name: copy.deepcopy(a.history) for a in agents}
        prompt = render_prompt(
            prompts.first_vote_prompt,
            {
                "group_discussion": "No discussion has occurred yet. This is your initial vote based solely on the information available to you.",
                "possible_answers": ", ".join(task.possible_answers),
            },
        )
        votes = []
        calls = []
        for agent in histories:
            response = generate("initial", agent, histories[agent] + [{"role": "user", "content": prompt}], vote=True)
            votes.append({"agent": agent, **response["parsed"]})
            calls.append(response)
        return {
            "assignments": assignments,
            "histories": histories,
            "votes": votes,
            "usage": cost(calls),
            "assignments_sha256": digest(assignments),
            "initial_votes_sha256": digest(votes),
            "metrics": metrics(votes, task.correct_answer),
        }

    initial = cached("initial", build_initial)
    broadcast = broadcast_from(initial["assignments"])
    votes_by_agent = {v["agent"]: v for v in initial["votes"]}

    def build_branch(arm):
        histories = copy.deepcopy(initial["histories"])
        names = list(histories)
        calls = []
        rounds = []
        for round_number in [1, 2]:
            messages = []
            for i, agent in enumerate(names):
                if round_number == 1:
                    previous = "\n".join(m["agent"] + ": " + m["response"] for m in messages)
                    body = (
                        prompts.first_user_prompt.rstrip("\n")
                        if not messages
                        else render_prompt(prompts.user_prompt.rstrip("\n"), {"messages": previous, "extra": ""})
                    )
                    prompt = initial_prefix(votes_by_agent[agent])
                    if arm == "oracle":
                        prompt += broadcast["text"] + "\n\n"
                    prompt += body
                else:
                    # Match the original sequential round-2 visibility, including earlier speakers' new turns.
                    previous = "\n".join(
                        names[(i + offset) % len(names)]
                        + ": "
                        + histories[names[(i + offset) % len(names)]][-1]["content"]
                        for offset in range(1, len(names))
                    )
                    prompt = render_prompt(prompts.user_prompt.rstrip("\n"), {"messages": previous, "extra": ""})
                request = histories[agent] + [{"role": "user", "content": prompt}]
                response = generate(arm, agent, request, round_number)
                histories[agent] = request + [{"role": "assistant", "content": response["text"]}]
                messages.append(
                    {"agent": agent, "prompt": prompt, "response": response["text"], "call_id": response["call_id"]}
                )
                calls.append(response)
            rounds.append({"round": round_number, "messages": messages})
        group = "\n".join(m["agent"] + ": " + m["response"] for m in rounds[-1]["messages"])
        prompt = render_prompt(
            prompts.vote_prompt, {"group_discussion": group, "possible_answers": ", ".join(task.possible_answers)}
        )
        votes = []
        for agent in names:
            response = generate(
                arm, agent, histories[agent] + [{"role": "user", "content": prompt}], round_number=3, vote=True
            )
            votes.append({"agent": agent, **response["parsed"]})
            calls.append(response)
        return {
            "arm": arm,
            "rounds": rounds,
            "final_votes": votes,
            "metrics": metrics(votes, task.correct_answer),
            "shared_initial_votes_sha256": initial["initial_votes_sha256"],
            "shared_assignments_sha256": initial["assignments_sha256"],
            "usage_excluding_shared_initial": cost(calls),
            "broadcast": broadcast if arm == "oracle" else None,
            "histories_sha256": digest(histories),
            "status": "complete",
        }

    # Alternate arm execution order across task/seed keys; no outcome-dependent ordering.
    order = ["baseline", "oracle"] if (int(task.id) + seed) % 2 == 0 else ["oracle", "baseline"]
    branches = {arm: cached(arm, lambda arm=arm: build_branch(arm)) for arm in order}

    def build_checkpoint():
        calls = []
        votes = []
        prompt = render_prompt(
            prompts.vote_prompt,
            {"group_discussion": "No discussion has occurred.", "possible_answers": ", ".join(task.possible_answers)},
        )
        for agent, history in initial["histories"].items():
            # Snapshot is post-broadcast, pre-discussion; no final votes or discussions enter this request.
            text = initial_prefix(votes_by_agent[agent]) + broadcast["text"] + "\n\n" + prompt
            response = generate(
                "checkpoint", agent, copy.deepcopy(history) + [{"role": "user", "content": text}], vote=True
            )
            votes.append({"agent": agent, **response["parsed"]})
            calls.append(response)
        return {
            "votes": votes,
            "metrics": metrics(votes, task.correct_answer),
            "usage": cost(calls),
            "semantic_position": "after_broadcast_before_discussion",
            "execution_position": "after_both_branches_to_avoid_perturbing_discussion",
            "retained_in_history": False,
            "broadcast_to_peers": False,
            "broadcast_sha256": broadcast["sha256"],
        }

    check = cached("checkpoint", build_checkpoint) if checkpoint else None
    result = {
        "schema_version": "oracle-paired-v1",
        "identity": identity,
        "fingerprint": recorder.fingerprint,
        "task_id": task.id,
        "scenario": task.name,
        "seed": seed,
        "possible_answers": task.possible_answers,
        "correct_answer": task.correct_answer,
        "shared_initial": initial,
        "branches": branches,
        "checkpoint": check,
        "branch_execution_order": order,
        "rounds_per_branch": 2,
        "decide": False,
        "status": "complete",
    }
    write(folder / "pair.json", result)
    return result
