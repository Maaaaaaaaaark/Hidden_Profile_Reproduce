"""Validate and reconstruct an existing Oracle trajectory without resampling it."""

import copy
import hashlib
from pathlib import Path

from hiddenbench.prompts import PromptSet, render_prompt
from oracle_experiment.analyze import validate_pair
from oracle_experiment.client import digest, read
from oracle_experiment.protocol import cost, initial_prefix, broadcast_from


def sha_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def restore(pair, prompts):
    initial = pair["shared_initial"]
    histories = copy.deepcopy(initial["histories"])
    names = list(histories)
    if names != [a["agent"] for a in initial["assignments"]]:
        raise ValueError("Source agent order mismatch")
    votes = {v["agent"]: v for v in initial["votes"]}
    packet = broadcast_from(initial["assignments"])
    for round_ in pair["branches"]["oracle"]["rounds"]:
        preceding = []
        for index, message in enumerate(round_["messages"]):
            agent = names[index]
            if round_["round"] == 1:
                body = (
                    prompts.first_user_prompt.rstrip("\n")
                    if not preceding
                    else render_prompt(
                        prompts.user_prompt.rstrip("\n"), {"messages": "\n".join(preceding), "extra": ""}
                    )
                )
                expected = initial_prefix(votes[agent]) + packet["text"] + "\n\n" + body
            else:
                expected = continuation_prompt(histories, names, index, prompts)
            if message["prompt"] != expected:
                raise ValueError("Source discussion prompt does not match the original protocol")
            histories[agent] += [
                {"role": "user", "content": message["prompt"]},
                {"role": "assistant", "content": message["response"]},
            ]
            preceding.append(f"{agent}: {message['response']}")
    if digest(histories) != pair["branches"]["oracle"]["histories_sha256"]:
        raise ValueError("Reconstructed source history hash mismatch")
    return histories


def continuation_prompt(histories, names, index, prompts):
    previous = "\n".join(
        names[(index + offset) % len(names)] + ": " + histories[names[(index + offset) % len(names)]][-1]["content"]
        for offset in range(1, len(names))
    )
    return render_prompt(prompts.user_prompt.rstrip("\n"), {"messages": previous, "extra": ""})


def load_sources(source_dir, preset, tasks, seeds, mock):
    """Read only. Require the complete requested source cohort before any model calls."""
    source_dir = Path(source_dir)
    manifest = read(source_dir / "manifest.json")
    unsigned = {k: v for k, v in manifest.items() if k != "fingerprint"}
    if manifest["fingerprint"] != digest(unsigned):
        raise ValueError("Source manifest fingerprint is invalid")
    if manifest["schema_version"] != "oracle-paired-v1" or manifest["preset"] != preset or manifest["mock"] != mock:
        raise ValueError("Source protocol, model preset, or mock/live status mismatch")
    prompts = PromptSet(**manifest["prompts"])
    bundles = {}
    missing = []
    for task in tasks:
        for seed in seeds:
            pair_id = f"task-{int(task.id):03d}-seed-{seed}"
            path = source_dir / "pairs" / pair_id / "pair.json"
            if not path.exists():
                missing.append(pair_id)
                continue
            pair = read(path)
            validate_pair(pair, manifest)
            expected = digest({"task": task.to_dict(), "seed": seed, "fingerprint": manifest["fingerprint"]})
            if pair["identity"] != expected or int(pair["task_id"]) != int(task.id) or pair["seed"] != seed:
                raise ValueError("Source task/seed/benchmark identity mismatch: " + pair_id)
            restore(pair, prompts)
            final_calls = []
            for agent in pair["shared_initial"]["histories"]:
                cache = source_dir / "calls" / pair_id / "oracle" / f"r3-{agent.replace(' ', '-')}" / "complete.json"
                if not cache.exists():
                    raise ValueError("Missing source round-2 final-vote usage cache: " + str(cache))
                call = read(cache)
                vote = next(v for v in pair["branches"]["oracle"]["final_votes"] if v["agent"] == agent)
                if call["parsed"] != {k: vote[k] for k in ["vote", "rationale"]}:
                    raise ValueError("Source final-vote cache does not match trajectory")
                final_calls.append(call)
            bundles[pair_id] = {
                "pair": pair,
                "pair_file_sha256": sha_file(path),
                "round2_final_usage": cost(final_calls),
                "final_cache_hashes": [digest(c) for c in final_calls],
            }
    if missing:
        raise ValueError(
            f"Source is incomplete: {len(missing)} requested pairs missing, e.g. {missing[:5]}. "
            "Finish/resume the two-round job first, or submit this continuation with --dependency=afterok:SOURCE_JOB_ID. "
            "No source pairs will be regenerated and no extension calls have started."
        )
    return manifest, prompts, bundles
