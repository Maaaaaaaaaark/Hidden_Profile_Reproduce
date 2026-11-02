import json

import pytest

from hiddenbench.ablation import _completed_keys
from hiddenbench.jsonl import repair_incomplete_tail


def test_valid_tail_without_newline_is_preserved(tmp_path):
    path = tmp_path / "model.jsonl"
    row = {"task_id": 1, "dup": 0, "trajectory": "free", "text": "x" * 20000}
    original = json.dumps(row).encode()
    path.write_bytes(original)
    assert _completed_keys(path) == {("1", 0, "free")}
    assert path.read_bytes() == original + b"\n"
    assert not list(tmp_path.glob("*.partial"))


def test_calls_tail_recovery_preserves_usage_and_backup(tmp_path):
    path = tmp_path / "model.calls.jsonl"
    saved = b'{"status":"ok","usage":{"completion_tokens":42}}\n'
    tail = b'{"status":"ok","usage":'
    path.write_bytes(saved + tail)
    repair_incomplete_tail(path)
    assert path.read_bytes() == saved
    assert next(tmp_path.glob("*.partial")).read_bytes() == tail
    repair_incomplete_tail(path)  # Repeated restarts do not create extra backups.
    assert len(list(tmp_path.glob("*.partial"))) == 1


@pytest.mark.parametrize("contents", [
    b'{"task_id":',  # A completed newline makes this corruption, not a partial write.
    b'broken\n{"task_id":1,"dup":0,"trajectory":"free"}',
])
def test_complete_or_interior_corruption_is_not_silently_dropped(tmp_path, contents):
    path = tmp_path / "model.jsonl"
    original = contents + b"\n"
    path.write_bytes(original)
    with pytest.raises(json.JSONDecodeError):
        _completed_keys(path)
    assert path.read_bytes() == original
