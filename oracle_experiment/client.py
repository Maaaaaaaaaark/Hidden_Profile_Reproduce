"""Immutable per-request seeds, durable response cache and auditable usage."""

from __future__ import annotations
import hashlib
import json
import os
from pathlib import Path
import threading
import time


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f".{os.getpid()}.{threading.get_ident()}.tmp")
    try:
        with temporary.open("w") as handle:
            json.dump(value, handle, ensure_ascii=False, indent=2)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def usage(events):
    values = [e for e in events if isinstance(e.get("usage"), dict)]
    return {
        "input": sum(e["usage"].get("prompt_tokens") or 0 for e in values),
        "output": sum(e["usage"].get("completion_tokens") or 0 for e in values),
        "unknown_usage_attempts": sum(
            not isinstance(e.get("usage"), dict)
            or e["usage"].get("prompt_tokens") is None
            or e["usage"].get("completion_tokens") is None
            for e in events
        ),
        "attempts": len(events),
    }


class FatalAPIError(RuntimeError):
    pass


class LiveTransport:
    def __init__(self, config, api_key):
        from openai import OpenAI

        self.client = OpenAI(api_key=api_key, base_url=config["base_url"], max_retries=0, timeout=config["timeout"])
        self.config = config

    def complete(self, messages, seed, allowed_votes=None):
        cfg = self.config
        kwargs = {
            "model": cfg["model"],
            "messages": messages,
            "temperature": cfg["temperature"],
            "max_tokens": cfg["max_tokens"],
            "extra_body": cfg["extra_body"],
        }
        if cfg["request_seed_supported"]:
            kwargs["seed"] = seed
        if allowed_votes is not None:
            kwargs["response_format"] = {"type": "json_object"}
        response = self.client.chat.completions.create(**kwargs)
        choice = response.choices[0]
        return dict(
            text=choice.message.content or "",
            finish_reason=choice.finish_reason,
            actual_model=response.model,
            usage=response.usage.model_dump() if response.usage else None,
            system_fingerprint=getattr(response, "system_fingerprint", None),
            request_seed_sent=seed if cfg["request_seed_supported"] else None,
        )


class MockTransport:
    def __init__(self):
        self.requests = []

    def complete(self, messages, seed, allowed_votes=None):
        self.requests.append({"messages": messages, "seed": seed, "vote": allowed_votes is not None})
        h = digest([messages, seed])
        index = int(h[:8], 16)
        if allowed_votes is not None:
            text = json.dumps(
                {"vote": allowed_votes[index % len(allowed_votes)], "rationale": f"Mock rationale {h[:12]}."}
            )
        else:
            text = f"Mock discussion {h[:12]}."
        return dict(
            text=text,
            finish_reason="stop",
            actual_model="mock",
            usage={
                "prompt_tokens": sum(len(m["content"]) // 4 + 1 for m in messages),
                "completion_tokens": len(text) // 4 + 1,
            },
        )


class Recorder:
    def __init__(self, root, transport, fingerprint, max_attempts=3):
        self.root = Path(root)
        self.transport = transport
        self.fingerprint = fingerprint
        self.max_attempts = max_attempts

    def generate(self, call_id, messages, seed_key, labels, allowed_votes=None):
        from hiddenbench.models import extract_json_object

        directory = self.root / "calls" / call_id
        base = {
            "messages": messages,
            "seed_key": seed_key,
            "allowed_votes": allowed_votes,
            "fingerprint": self.fingerprint,
            "labels": labels,
        }
        signature = digest(base)
        directory.mkdir(parents=True, exist_ok=True)
        cached = directory / "complete.json"
        if cached.exists():
            result = read(cached)
            if result["signature"] != signature:
                raise ValueError("Cached call context changed: " + call_id)
            return result
        attempt_paths = sorted(directory.glob("attempt-*.json"))
        events = [read(p) for p in attempt_paths]
        if any(e["signature"] != signature for e in events):
            raise ValueError("Cached attempt context changed")
        for e in events:
            if e.get("status") == "ok":
                result = {
                    "signature": signature,
                    "text": e["text"],
                    "parsed": e.get("parsed"),
                    "usage": usage(events),
                    "call_id": call_id,
                    "finish_reason": e["finish_reason"],
                }
                write(cached, result)
                return result
        request = [dict(m) for m in messages]
        if allowed_votes is not None:
            request.append(
                {"role": "user", "content": "Return only one valid JSON object. Do not include markdown or commentary."}
            )
        # Restore failed parse retries; completed response caches are never sampled again.
        for e in events:
            if e.get("status") == "invalid_output" and allowed_votes is not None:
                request += [
                    {"role": "assistant", "content": e.get("text", "")},
                    {
                        "role": "user",
                        "content": "Return the requested valid JSON with an allowed vote and non-empty rationale.",
                    },
                ]
        for _ in range(self.max_attempts):
            index = len(events) + 1
            seed = int(digest([seed_key, index])[:8], 16) % (2**31)
            event = {
                "signature": signature,
                "call_id": call_id,
                "attempt": index,
                "labels": labels,
                "seed": seed,
                "messages": request.copy(),
                "status": "in_flight",
                "usage": None,
            }
            path = directory / f"attempt-{index:04d}.json"
            write(path, event)
            started = time.monotonic()
            try:
                response = self.transport.complete(request, seed, allowed_votes)
                event.update(response)
                if response["finish_reason"] == "length":
                    raise ValueError("Length-limited response")
                if not response["text"].strip():
                    raise ValueError("Empty response")
                if allowed_votes is not None:
                    parsed = extract_json_object(response["text"])
                    if (
                        parsed.get("vote") not in allowed_votes
                        or not isinstance(parsed.get("rationale"), str)
                        or not parsed["rationale"].strip()
                    ):
                        raise ValueError("Invalid vote or rationale")
                    event["parsed"] = {"vote": parsed["vote"], "rationale": parsed["rationale"]}
                event["status"] = "ok"
            except Exception as exc:
                status = getattr(exc, "status_code", None)
                # Never persist exception text, which can contain provider URLs or credentials.
                event.update(
                    status="invalid_output" if "text" in event else "api_error",
                    error_type=type(exc).__name__,
                    http_status=status,
                )
                if status in (400, 401, 402, 403, 404, 422):
                    event["fatal"] = True
            event["wall_seconds"] = time.monotonic() - started
            write(path, event)
            events.append(event)
            if event.get("fatal"):
                raise FatalAPIError(
                    f"Provider rejected request (HTTP {event['http_status']}); inspect endpoint/model/key settings."
                )
            if event["status"] == "ok":
                result = {
                    "signature": signature,
                    "text": event["text"],
                    "parsed": event.get("parsed"),
                    "usage": usage(events),
                    "call_id": call_id,
                    "finish_reason": event["finish_reason"],
                }
                write(cached, result)
                return result
            if allowed_votes is not None and event["status"] == "invalid_output":
                request += [
                    {"role": "assistant", "content": event.get("text", "")},
                    {
                        "role": "user",
                        "content": "Return the requested valid JSON with an allowed vote and non-empty rationale.",
                    },
                ]
            if event["status"] == "api_error":
                time.sleep(min(2 ** (index - 1), 8))
        raise RuntimeError(
            "Call attempts exhausted; resubmission continues this call without replacing earlier successes: " + call_id
        )
