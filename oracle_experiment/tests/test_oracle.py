import copy
from dataclasses import replace
from pathlib import Path
import random

import pytest

from oracle_experiment.client import LiveTransport, MockTransport, Recorder, digest, read, usage
from oracle_experiment.protocol import broadcast_from, metrics, run_pair
from oracle_experiment.run import ROOT, ensure_manifest, main
from oracle_experiment.analyze import analyze, validate_pair
from hiddenbench.benchmark import load_json_benchmark
from hiddenbench.prompts import load_prompts
from hiddenbench.simulator import instantiate_agents, speak_round, collect_final_votes, Profile
from hiddenbench.ablation import _initial_votes


@pytest.fixture
def setup(tmp_path):
    task = load_json_benchmark(ROOT / "data/benchmark.json")[0]
    transport = MockTransport()
    recorder = Recorder(tmp_path, transport, "test-fingerprint", max_attempts=1)
    return task, transport, recorder, load_prompts(), tmp_path


def test_pair_broadcast_and_checkpoint_isolation(setup, tmp_path):
    task, transport, recorder, prompts, output = setup
    pair = run_pair(task, 2026, recorder, prompts, output)
    n = len(task.hidden_information)
    assert len(transport.requests) == 8 * n
    validate_pair(pair, {"fingerprint": recorder.fingerprint})
    initial = pair["shared_initial"]
    packet = broadcast_from(initial["assignments"])
    assert sorted(f for e in packet["entries"] for f in e["facts"]) == sorted(task.hidden_information)
    for arm in ["baseline", "oracle"]:
        assert pair["branches"][arm]["shared_initial_votes_sha256"] == digest(initial["votes"])
        assert pair["branches"][arm]["shared_assignments_sha256"] == digest(initial["assignments"])
        for message in pair["branches"][arm]["rounds"][0]["messages"]:
            assert (packet["text"] in message["prompt"]) == (arm == "oracle")
    all_speeches = [
        m["response"] for branch in pair["branches"].values() for r in branch["rounds"] for m in r["messages"]
    ]
    for request in transport.requests[-n:]:
        text = "\n".join(m["content"] for m in request["messages"])
        assert packet["text"] in text
        assert all(speech not in text for speech in all_speeches)
        assert len(request["messages"]) == 3  # original system, isolated checkpoint, JSON-format instruction
    without = tmp_path / "without-checkpoint"
    other = MockTransport()
    reduced = run_pair(task, 2026, Recorder(without, other, "test-fingerprint"), prompts, without, checkpoint=False)
    assert pair["branches"] == reduced["branches"]
    assert pair["shared_initial"] == reduced["shared_initial"]
    assert transport.requests[:-n] == other.requests
    # No labels/answers are used to select or compose the packet.
    alternate = replace(
        task,
        correct_answer=task.possible_answers[1]
        if task.correct_answer != task.possible_answers[1]
        else task.possible_answers[0],
    )
    alternative = MockTransport()
    location = tmp_path / "answer-invariance"
    run_pair(alternate, 2026, Recorder(location, alternative, "test-fingerprint"), prompts, location)
    assert alternative.requests == transport.requests


def test_baseline_prompts_match_existing_simulator(setup):
    task, transport, recorder, prompts, output = setup
    pair = run_pair(task, 2026, recorder, prompts, output)
    pair_id = "task-001-seed-2026"
    names = [a["agent"] for a in pair["shared_initial"]["assignments"]]
    call_order = [
        (stage, round_, name)
        for stage, round_ in [("initial", 0), ("baseline", 1), ("baseline", 2), ("baseline", 3)]
        for name in names
    ]
    expected = [
        read(output / "calls" / pair_id / stage / f"r{round_}-{name.replace(' ', '-')}" / "attempt-0001.json")
        for stage, round_, name in call_order
    ]

    class Replay:
        def __init__(self):
            self.index = 0

        def take(self, messages, is_vote):
            event = expected[self.index]
            self.index += 1
            request = copy.deepcopy(messages)
            if is_vote:
                request.append(
                    {
                        "role": "user",
                        "content": "Return only one valid JSON object. Do not include markdown or commentary.",
                    }
                )
            assert request == event["messages"]
            return event["parsed"] if is_vote else event["text"]

        def chat(self, messages):
            return self.take(messages, False)

        def chat_json(self, messages, schema):
            return self.take(messages, True)

    replay = Replay()
    agents, assignments = instantiate_agents(
        task, replay, Profile.HIDDEN, prompts, random.Random(2026), extra_prompt="", special_agent_ratio=1.0
    )
    assert assignments == pair["shared_initial"]["assignments"]
    initial = _initial_votes(agents, task, prompts)
    for round_ in range(2):
        messages = speak_round(agents, round_, initial, prompts, "")
        assert messages == [
            {k: v for k, v in m.items() if k != "call_id"}
            for m in pair["branches"]["baseline"]["rounds"][round_]["messages"]
        ]
    final = collect_final_votes(agents, prompts, task.possible_answers, messages)
    assert [{k: v for k, v in vote.items() if k != "attempts"} for vote in final] == pair["branches"]["baseline"][
        "final_votes"
    ]
    assert replay.index == len(expected)


def test_homologous_seeds_and_resume(setup):
    task, transport, recorder, prompts, output = setup
    first = run_pair(task, 2026, recorder, prompts, output)
    size = len(transport.requests)
    second = run_pair(task, 2026, recorder, prompts, output)
    assert first == second and len(transport.requests) == size
    for path in (output / "calls/task-001-seed-2026/baseline").glob("*/attempt-0001.json"):
        oracle = Path(str(path).replace("/baseline/", "/oracle/"))
        assert read(path)["seed"] == read(oracle)["seed"]
    with pytest.raises(ValueError, match="identity"):
        run_pair(task, 2026, Recorder(output, transport, "different-model"), prompts, output)


def test_checkpoint_never_in_discussion_when_run_order_reversed(setup):
    task, transport, recorder, prompts, output = setup
    a = run_pair(task, 2026, recorder, prompts, output)
    b = run_pair(task, 2027, recorder, prompts, output)
    assert a["branch_execution_order"] == list(reversed(b["branch_execution_order"]))
    for pair in [a, b]:
        rationales = [v["rationale"] for v in pair["checkpoint"]["votes"]]
        for branch in pair["branches"].values():
            for round_ in branch["rounds"]:
                for message in round_["messages"]:
                    assert all(rationale not in message["prompt"] for rationale in rationales)


def test_partial_failure_resume_retains_initial_votes(setup, monkeypatch):
    task, transport, recorder, prompts, output = setup
    original = transport.complete
    counter = 0

    def fail_once(*args, **kwargs):
        nonlocal counter
        counter += 1
        if counter == len(task.hidden_information) + 2:
            raise ConnectionError("Synthetic network interruption")
        return original(*args, **kwargs)

    monkeypatch.setattr(transport, "complete", fail_once)
    monkeypatch.setattr("oracle_experiment.client.time.sleep", lambda _: None)
    with pytest.raises(RuntimeError, match="exhausted"):
        run_pair(task, 2026, recorder, prompts, output)
    path = output / "pairs/task-001-seed-2026/initial.json"
    saved = path.read_bytes()
    result = run_pair(task, 2026, recorder, prompts, output)
    assert result["status"] == "complete" and path.read_bytes() == saved
    assert counter == 8 * len(task.hidden_information) + 1
    attempts = [read(p) for p in (output / "calls").glob("**/attempt-*.json")]
    assert usage(attempts)["unknown_usage_attempts"] == 1


@pytest.mark.parametrize("failure", ["invalid-json", "length"])
def test_invalid_outputs_are_retried_and_counted(tmp_path, failure):
    class FirstBad(MockTransport):
        def complete(self, messages, seed, allowed_votes=None):
            result = super().complete(messages, seed, allowed_votes)
            if len(self.requests) == 1:
                if failure == "length":
                    result["finish_reason"] = "length"
                else:
                    result["text"] = "not json"
            return result

    transport = FirstBad()
    recorder = Recorder(tmp_path, transport, "test")
    result = recorder.generate("vote", [{"role": "user", "content": "Vote."}], ["vote"], {}, ["A", "B"])
    assert result["usage"]["attempts"] == 2 and result["usage"]["input"] > 0
    assert transport.requests[0]["seed"] != transport.requests[1]["seed"]
    assert "Return the requested valid JSON" in transport.requests[1]["messages"][-1]["content"]
    assert result == recorder.generate("vote", [{"role": "user", "content": "Vote."}], ["vote"], {}, ["A", "B"])
    assert len(transport.requests) == 2


def test_crash_after_successful_attempt_recovers_without_call(tmp_path):
    transport = MockTransport()
    recorder = Recorder(tmp_path, transport, "test")
    args = ("chat", [{"role": "user", "content": "Speak."}], ["chat"], {})
    first = recorder.generate(*args)
    (tmp_path / "calls/chat/complete.json").unlink()
    assert recorder.generate(*args) == first
    assert len(transport.requests) == 1


def test_plain_text_retry_does_not_add_json_instruction_on_resume(tmp_path):
    class FirstEmpty(MockTransport):
        def complete(self, messages, seed, allowed_votes=None):
            result = super().complete(messages, seed, allowed_votes)
            if len(self.requests) == 1:
                result["text"] = ""
            return result

    transport = FirstEmpty()
    recorder = Recorder(tmp_path, transport, "test", max_attempts=1)
    args = ("chat", [{"role": "user", "content": "Speak."}], ["chat"], {})
    with pytest.raises(RuntimeError):
        recorder.generate(*args)
    recorder.generate(*args)
    assert transport.requests[0]["messages"] == transport.requests[1]["messages"]


def test_task_balanced_analysis_actual_cost_and_missing_pairs(tmp_path):
    assert (
        main(
            [
                "--preset",
                "qwen",
                "--mock",
                "--task-ids",
                "1,4",
                "--duplications",
                "2",
                "--max-workers",
                "2",
                "--output-dir",
                str(tmp_path),
            ]
        )
        == 0
    )
    summary = read(tmp_path / "summary.json")
    assert summary["complete_pairs"] == 4
    pairs = [read(p) for p in (tmp_path / "pairs").glob("*/pair.json")]
    expected = 0
    for pair in pairs:
        initial = pair["shared_initial"]["usage"]
        checkpoint = pair["checkpoint"]["usage"]
        branches = [v["usage_excluding_shared_initial"] for v in pair["branches"].values()]
        expected += sum(v["input"] + v["output"] for v in [initial, checkpoint] + branches)
    assert summary["all_recorded_attempt_usage_including_incomplete_pairs"]["total_tokens"] == expected
    # Removing a pair from complete-case analysis does NOT erase its recorded spending.
    (tmp_path / "pairs/task-001-seed-2026/pair.json").unlink()
    second = analyze(tmp_path)
    assert second["complete_pairs"] == 3 and second["missing_pair_keys"] == [(1, 2026)]
    assert second["all_recorded_attempt_usage_including_incomplete_pairs"]["total_tokens"] == expected
    assert second["complete_pairs_per_task"] == {1: 1, 4: 2}
    all_tasks = []
    for task in [1, 4]:
        scores = [
            p["branches"]["oracle"]["metrics"]["average_accuracy"]
            for p in pairs
            if p["task_id"] == task and (task, p["seed"]) != (1, 2026)
        ]
        all_tasks.append(sum(scores) / len(scores))
    assert second["task_balanced_complete_case"]["oracle"]["accuracy"]["mean"] == sum(all_tasks) / 2
    # A second identical invocation restores pair.json using cached messages, without changing attempt files.
    before = {str(p): p.read_bytes() for p in (tmp_path / "calls").glob("**/attempt-*.json")}
    assert (
        main(
            [
                "--preset",
                "qwen",
                "--mock",
                "--task-ids",
                "1,4",
                "--duplications",
                "2",
                "--max-workers",
                "2",
                "--output-dir",
                str(tmp_path),
            ]
        )
        == 0
    )
    assert before == {str(p): p.read_bytes() for p in (tmp_path / "calls").glob("**/attempt-*.json")}


def test_manifest_rejects_mixing_models_or_mock(tmp_path):
    ensure_manifest(tmp_path, {"mock": True, "model": "A"})
    with pytest.raises(ValueError, match="manifest changed"):
        ensure_manifest(tmp_path, {"mock": False, "model": "A"})
    with pytest.raises(ValueError, match="manifest changed"):
        ensure_manifest(tmp_path, {"mock": True, "model": "B"})


def test_strict_majority_ties_fail_and_unknown_cost_not_zero():
    assert not metrics([{"vote": "A"}, {"vote": "B"}], "A")["strict_majority_correct"]
    assert usage([{"usage": None}, {"usage": {}}, {"usage": {"prompt_tokens": 4, "completion_tokens": 2}}]) == {
        "input": 4,
        "output": 2,
        "unknown_usage_attempts": 2,
        "attempts": 3,
    }


@pytest.mark.parametrize("seed_supported", [True, False])
def test_live_request_seed_policy_without_network(monkeypatch, seed_supported):
    from types import SimpleNamespace
    import openai

    captured = []

    def create(**kwargs):
        captured.append(kwargs)
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content="ok"), finish_reason="stop")],
            model="served-model",
            usage=None,
            system_fingerprint=None,
        )

    monkeypatch.setattr(
        openai, "OpenAI", lambda **_: SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    )
    config = dict(
        base_url="http://127.0.0.1:1/v1",
        timeout=180,
        model="served-model",
        temperature=0.7,
        max_tokens=1024,
        extra_body={},
        request_seed_supported=seed_supported,
    )
    transport = LiveTransport(config, "test-only")
    response = transport.complete([{"role": "user", "content": "Vote."}], 42, ["A", "B"])
    assert captured[0].get("seed") == (42 if seed_supported else None)
    assert response["request_seed_sent"] == (42 if seed_supported else None)
    assert captured[0]["response_format"] == {"type": "json_object"}
    assert captured[0]["max_tokens"] == 1024
    assert "allowed_votes" not in captured[0]


def test_output_lock_blocks_duplicate_writer(tmp_path):
    import fcntl

    with (tmp_path / ".run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with pytest.raises(SystemExit):
            main(
                ["--preset", "qwen", "--mock", "--task-ids", "1", "--duplications", "1", "--output-dir", str(tmp_path)]
            )
    assert not (tmp_path / "manifest.json").exists()
