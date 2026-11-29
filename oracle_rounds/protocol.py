"""One Oracle discussion path to round 15; private votes never enter history."""

import copy
from pathlib import Path

from hiddenbench.prompts import render_prompt
from oracle_experiment.client import digest, read, write
from oracle_experiment.protocol import metrics, cost
from .source import restore, continuation_prompt

CHECKPOINTS = (3, 5, 10, 15)


def extend_pair(bundle, recorder, prompts, output, checkpoints=CHECKPOINTS):
    pair = bundle["pair"]
    task_id, seed = pair["task_id"], pair["seed"]
    pair_id = f"task-{int(task_id):03d}-seed-{seed}"
    folder = Path(output) / "pairs" / pair_id
    identity = digest([digest(bundle), recorder.fingerprint, list(checkpoints)])

    def cached(name, build):
        path = folder / (name + ".json")
        if path.exists():
            wrapper = read(path)
            if wrapper["identity"] != identity:
                raise ValueError("Continuation cache identity mismatch")
            return wrapper["data"]
        result = build()
        write(path, {"identity": identity, "data": result})
        return result

    frozen = cached("source_snapshot", lambda: bundle)
    if frozen != bundle:
        raise ValueError("Source data changed after continuation started")
    histories = restore(pair, prompts)
    names = list(histories)
    rounds = []
    snapshots = {}

    def generate(phase, agent, history, round_number, vote=False):
        return recorder.generate(
            f"{pair_id}/{phase}/r{round_number}-{agent.replace(' ', '-')}",
            history,
            [str(task_id), seed, "final" if vote else "discussion", round_number + 1 if vote else round_number, agent],
            {"task_id": task_id, "seed": seed, "stage": phase, "round": round_number, "agent": agent},
            pair["possible_answers"] if vote else None,
        )

    for round_number in range(3, max(checkpoints) + 1):

        def build_round():
            # Work on a private copy: cached and newly generated rounds are replayed identically below.
            current = copy.deepcopy(histories)
            messages, calls = [], []
            for index, agent in enumerate(names):
                prompt = continuation_prompt(current, names, index, prompts)
                request = current[agent] + [{"role": "user", "content": prompt}]
                response = generate("discussion", agent, request, round_number)
                current[agent] = request + [{"role": "assistant", "content": response["text"]}]
                messages.append(
                    {"agent": agent, "prompt": prompt, "response": response["text"], "call_id": response["call_id"]}
                )
                calls.append(response)
            return {
                "round": round_number,
                "messages": messages,
                "usage": cost(calls),
                "histories_sha256": digest(current),
            }

        result = cached(f"round-{round_number:02d}", build_round)
        for index, message in enumerate(result["messages"]):
            agent = names[index]
            if message["agent"] != agent or message["prompt"] != continuation_prompt(histories, names, index, prompts):
                raise ValueError("Saved continuation visibility/order mismatch")
            histories[agent] += [
                {"role": "user", "content": message["prompt"]},
                {"role": "assistant", "content": message["response"]},
            ]
        if digest(histories) != result["histories_sha256"]:
            raise ValueError("Saved continuation history hash mismatch")
        rounds.append(result)
        if round_number in checkpoints:
            snapshots[round_number] = copy.deepcopy(histories)
    votes = {}
    # All voting runs AFTER discussion generation; earlier diagnostic calls cannot perturb later discussion.
    for round_number in checkpoints:

        def build_vote():
            messages = next(r["messages"] for r in rounds if r["round"] == round_number)
            group = "\n".join(m["agent"] + ": " + m["response"] for m in messages)
            prompt = render_prompt(
                prompts.vote_prompt,
                {"group_discussion": group, "possible_answers": ", ".join(pair["possible_answers"])},
            )
            calls, result = [], []
            for agent in names:
                response = generate(
                    "vote",
                    agent,
                    snapshots[round_number][agent] + [{"role": "user", "content": prompt}],
                    round_number,
                    vote=True,
                )
                calls.append(response)
                result.append({"agent": agent, **response["parsed"]})
            return {
                "round": round_number,
                "votes": result,
                "metrics": metrics(result, pair["correct_answer"]),
                "usage": cost(calls),
                "retained_in_history": False,
                "broadcast_to_peers": False,
                "snapshot_sha256": digest(snapshots[round_number]),
                "execution_position": "after_round_15_discussion",
            }

        votes[str(round_number)] = cached(f"vote-{round_number:02d}", build_vote)
    result = {
        "schema_version": "oracle-rounds-v1",
        "status": "complete",
        "identity": identity,
        "fingerprint": recorder.fingerprint,
        "task_id": task_id,
        "seed": seed,
        "source_bundle_sha256": digest(bundle),
        "source_pair_file_sha256": bundle["pair_file_sha256"],
        "rounds": rounds,
        "checkpoints": votes,
        "max_round": max(checkpoints),
        "decide": False,
    }
    write(folder / "result.json", result)
    return result
