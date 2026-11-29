import copy
from pathlib import Path

import pytest

from oracle_experiment.client import MockTransport, Recorder, digest, read
from oracle_experiment.run import main as source_main
from hiddenbench.benchmark import load_json_benchmark
from hiddenbench.simulator import AgentState, speak_round
from oracle_rounds.source import load_sources, restore, sha_file
from oracle_rounds.protocol import extend_pair
from oracle_rounds.run import main, ROOT
from oracle_rounds.analyze import analyze


@pytest.fixture
def source(tmp_path):
    directory = tmp_path / "source"
    assert (
        source_main(
            ["--preset", "qwen", "--mock", "--task-ids", "1,4", "--duplications", "1", "--output-dir", str(directory)]
        )
        == 0
    )
    tasks = [t for t in load_json_benchmark(ROOT / "data/benchmark.json") if int(t.id) in [1, 4]]
    manifest, prompts, bundles = load_sources(directory, "qwen", tasks, [2026], True)
    return directory, tasks, manifest, prompts, bundles


def test_restored_histories_exact_and_no_private_votes(source):
    directory, tasks, manifest, prompts, bundles = source
    for bundle in bundles.values():
        pair = bundle["pair"]
        histories = restore(pair, prompts)
        assert digest(histories) == pair["branches"]["oracle"]["histories_sha256"]
        assert all(len(history) == 5 for history in histories.values())
        hidden_rationales = [
            v["rationale"] for v in pair["branches"]["oracle"]["final_votes"] + pair["checkpoint"]["votes"]
        ]
        for history in histories.values():
            assert all(r not in str(history) for r in hidden_rationales)
    damaged = copy.deepcopy(next(iter(bundles.values()))["pair"])
    damaged["branches"]["oracle"]["rounds"][0]["messages"][0]["prompt"] += " altered"
    with pytest.raises(ValueError, match="prompt"):
        restore(damaged, prompts)


def test_missing_source_refused_before_any_generation(source, tmp_path):
    directory, tasks, manifest, prompts, bundles = source
    with pytest.raises(ValueError, match="Source is incomplete"):
        load_sources(directory, "qwen", tasks, [2026, 2027], True)
    with pytest.raises(ValueError, match="model preset"):
        load_sources(directory, "gemma", tasks, [2026], True)
    with pytest.raises(ValueError, match="mock/live"):
        load_sources(directory, "qwen", tasks, [2026], False)
    target = tmp_path / "must-not-exist"
    with pytest.raises(ValueError, match="Source is incomplete"):
        main(["--preset", "qwen", "--mock", "--source-dir", str(directory), "--output-dir", str(target)])
    assert not target.exists()


def test_all_rounds_checkpoint_isolation_and_replay(source, tmp_path):
    _, _, _, prompts, bundles = source
    bundle = next(iter(bundles.values()))
    output = tmp_path / "extension"
    transport = MockTransport()
    result = extend_pair(bundle, Recorder(output, transport, "test"), prompts, output)
    n = len(bundle["pair"]["shared_initial"]["histories"])
    assert len(transport.requests) == 17 * n  # 13 added discussion rounds, 4 isolated vote batches
    assert [r["round"] for r in result["rounds"]] == list(range(3, 16))
    assert all(not r["vote"] for r in transport.requests[: 13 * n])
    assert all(r["vote"] for r in transport.requests[13 * n :])
    for offset, round_ in enumerate([3, 5, 10, 15]):
        for request in transport.requests[(13 + offset) * n : (14 + offset) * n]:
            # Own assistant turns only, plus visible peer messages inside the ordinary prompts.
            assert sum(m["role"] == "assistant" for m in request["messages"]) == round_
            future = [m["response"] for r in result["rounds"] if r["round"] > round_ for m in r["messages"]]
            assert all(response not in str(request["messages"]) for response in future)
    second = MockTransport()
    other = tmp_path / "last-vote-only"
    reduced = extend_pair(bundle, Recorder(other, second, "test"), prompts, other, checkpoints=(15,))
    assert result["rounds"] == reduced["rounds"]
    assert result["checkpoints"]["15"] == reduced["checkpoints"]["15"]
    assert transport.requests[: 13 * n] == second.requests[: 13 * n]
    # Existing source speaker order/visibility is preserved for every later round.
    events = iter(transport.requests[: 13 * n])
    replies = iter(m["response"] for r in result["rounds"] for m in r["messages"])

    class Replay:
        def chat(self, messages):
            assert messages == next(events)["messages"]
            return next(replies)

    agents = [AgentState(name, Replay(), history, True) for name, history in restore(bundle["pair"], prompts).items()]
    for r in range(3, 16):
        messages = speak_round(agents, r - 1, bundle["pair"]["shared_initial"]["votes"], prompts, "")
        expected = result["rounds"][r - 3]["messages"]
        assert messages == [{k: v for k, v in m.items() if k != "call_id"} for m in expected]
    before = len(transport.requests)
    assert extend_pair(bundle, Recorder(output, transport, "test"), prompts, output) == result
    assert len(transport.requests) == before


def test_resume_after_mid_round_failure_keeps_source_and_successes(source, tmp_path, monkeypatch):
    directory, _, _, prompts, bundles = source
    original = {str(p): sha_file(p) for p in directory.rglob("*.json")}
    bundle = next(iter(bundles.values()))
    transport = MockTransport()
    complete = transport.complete
    count = 0

    def flaky(*args, **kwargs):
        nonlocal count
        count += 1
        if count == 6:
            raise ConnectionError("synthetic failure")
        return complete(*args, **kwargs)

    monkeypatch.setattr(transport, "complete", flaky)
    monkeypatch.setattr("oracle_experiment.client.time.sleep", lambda _: None)
    out = tmp_path / "resume"
    recorder = Recorder(out, transport, "test", max_attempts=1)
    with pytest.raises(RuntimeError, match="exhausted"):
        extend_pair(bundle, recorder, prompts, out)
    completed = {str(p): p.read_bytes() for p in (out / "calls").glob("**/complete.json")}
    result = extend_pair(bundle, recorder, prompts, out)
    assert result["status"] == "complete"
    assert count == 17 * len(bundle["pair"]["shared_initial"]["histories"]) + 1
    assert all(Path(p).read_bytes() == value for p, value in completed.items())
    assert original == {str(p): sha_file(p) for p in directory.rglob("*.json")}


def test_cli_readonly_preflight_and_costs_matched_missing(source, tmp_path):
    directory, _, _, _, bundles = source
    out = tmp_path / "run"
    args = ["--preset", "qwen", "--mock", "--source-dir", str(directory), "--task-ids", "1,4", "--duplications", "1"]
    before = {str(p): sha_file(p) for p in directory.rglob("*") if p.is_file()}
    assert main(args + ["--preflight"]) == 0
    assert main(args + ["--output-dir", str(out), "--max-workers", "2"]) == 0
    summary = read(out / "summary.json")
    assert summary["complete_pairs"] == 2
    actual = summary["actual_additional_usage_including_retries_and_incomplete_pairs"]
    assert actual["attempts"] == 17 * sum(len(b["pair"]["shared_initial"]["histories"]) for b in bundles.values())
    all_costs = []
    for path in (out / "pairs").glob("*/result.json"):
        result = read(path)
        bundle = bundles[path.parent.name]
        costs = [r["usage"] for r in result["rounds"]] + [v["usage"] for v in result["checkpoints"].values()]
        all_costs.extend(costs)
        for r in [3, 5, 10, 15]:
            for key in ["input", "output"]:
                pair = bundle["pair"]
                expected = (
                    pair["shared_initial"]["usage"][key]
                    + pair["branches"]["oracle"]["usage_excluding_shared_initial"][key]
                    - bundle["round2_final_usage"][key]
                )
                expected += (
                    sum(x["usage"][key] for x in result["rounds"] if x["round"] <= r)
                    + result["checkpoints"][str(r)]["usage"][key]
                )
                # Per-task means have one seed in this fixture; inspect CSV independently.
                import csv

                rows = list(csv.DictReader((out / "per_pair_round.csv").open()))
                row = next(x for x in rows if int(x["task_id"]) == pair["task_id"] and int(x["round"]) == r)
                assert int(row[key + "_tokens"]) == expected
    assert actual["total_tokens"] == sum(c["input"] + c["output"] for c in all_costs)
    assert before == {str(p): sha_file(p) for p in directory.rglob("*") if p.is_file()}
    path = out / "pairs/task-001-seed-2026/result.json"
    path.unlink()
    partial = analyze(out)
    assert partial["complete_pairs"] == 1 and partial["tasks_with_complete_pairs"] == 1
    assert partial["actual_additional_usage_including_retries_and_incomplete_pairs"] == actual
    assert main(args + ["--output-dir", str(out), "--max-workers", "2"]) == 0
    changed = args + ["--output-dir", str(out), "--max-workers", "1"]
    with pytest.raises(SystemExit):
        main(changed)


def test_no_nested_source_output(source):
    directory, _, _, _, _ = source
    with pytest.raises(SystemExit):
        main(["--preset", "qwen", "--mock", "--source-dir", str(directory), "--output-dir", str(directory / "new")])
