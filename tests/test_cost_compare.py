from __future__ import annotations

from hiddenbench.benchmark import BenchmarkTask
from hiddenbench.cost_compare import _usage, run_cost_trajectory
from hiddenbench.models import OpenAICompatibleClient, capture_usage


class FakeModel:
    model_name = "fake"

    def __init__(self):
        self.chat_calls = []
        self.json_calls = []

    def chat(self, messages):
        self.chat_calls.append(list(messages))
        return "message"

    def chat_json(self, messages, schema):
        self.json_calls.append(list(messages))
        return {"vote": schema["properties"]["vote"]["enum"][0], "rationale": "reason"}


def task():
    return BenchmarkTask(
        id=1,
        name="tiny",
        description="Choose.",
        shared_information=["Shared."],
        hidden_information=["Hidden A.", "Hidden B."],
        possible_answers=["A", "B"],
        correct_answer="A",
    )


def test_clean_protocols_execute_only_required_calls():
    expected = {
        "full_profile": (0, 2, 0),
        "a0_free_15": (30, 4, 15),
        "author_stage1_stage2": (6, 4, 3),
    }
    for condition, (chat_calls, json_calls, rounds) in expected.items():
        model = FakeModel()
        result = run_cost_trajectory(task(), model, 0, 2026, condition)
        assert len(model.chat_calls) == chat_calls
        assert len(model.json_calls) == json_calls
        assert len(result["rounds"]) == rounds
        assert result["metrics"]["average_accuracy"] == 1.0
        assert result["metrics"]["strict_majority_correct"] is True


def test_capture_usage_adds_labels_and_exact_totals():
    client = OpenAICompatibleClient.__new__(OpenAICompatibleClient)
    client.model_name = "fake"
    client.usage_log_path = None
    with capture_usage(task_id="1", condition="full_profile") as tracker:
        client._log_call(
            0,
            0.0,
            status="ok",
            finish_reason="stop",
            usage={"prompt_tokens": 11, "completion_tokens": 3},
        )
    assert tracker["events"][0]["task_id"] == "1"
    assert tracker["events"][0]["condition"] == "full_profile"
    assert _usage(tracker["events"])["total_tokens"] == 14
