"""Independent, resumable paired Oracle disclosure evaluation (no training)."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict
import fcntl
import hashlib
import importlib.metadata
import os
from pathlib import Path
import threading

from hiddenbench.benchmark import load_json_benchmark
from hiddenbench.prompts import load_prompts
from .client import FatalAPIError, LiveTransport, MockTransport, Recorder, digest, read, write
from .protocol import run_pair

ROOT = Path(__file__).resolve().parents[1]
PRESETS = {
    "qwen": ("Qwen/Qwen3.5-27B-FP8", "http://127.0.0.1:18455/v1", 0.7, True),
    "gemma": ("google/gemma-4-E4B-it", "http://127.0.0.1:18456/v1", 1.0, True),
    "deepseek": ("deepseek-flash", "https://api.deepseek.com", 0.7, False),
}


def source_hashes():
    paths = list((ROOT / "oracle_experiment").glob("*.py"))
    paths += list((ROOT / "oracle_experiment/scripts").glob("*.slurm"))
    paths += list((ROOT / "src/hiddenbench").glob("*.py"))
    return {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(paths)}


def ensure_manifest(output, manifest):
    path = output / "manifest.json"
    if path.exists():
        if read(path) != manifest:
            raise ValueError(
                "Resume manifest changed. Restore the original configuration/code or choose a NEW output directory."
            )
    else:
        if (output / "calls").exists() or (output / "pairs").exists():
            raise ValueError("Existing experiment data has no manifest; refusing to mix results.")
        write(path, manifest)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preset", choices=PRESETS, required=True)
    parser.add_argument("--benchmark", type=Path, default=ROOT / "data/benchmark.json")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--task-ids", help="Comma-separated subset; omit for all 65 tasks.")
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--duplications", type=int, default=10)
    parser.add_argument("--max-workers", type=int, default=1)
    parser.add_argument("--base-url")
    parser.add_argument("--api-key-env", default="DEEPSEEK_API_KEY")
    parser.add_argument("--timeout", type=float, default=180)
    parser.add_argument(
        "--server-identity", type=Path, help="Serving snapshot/settings JSON, recorded in the frozen manifest."
    )
    parser.add_argument("--mock", action="store_true", help="Synthetic output only; no API calls.")
    args = parser.parse_args(argv)
    if min(args.duplications, args.max_workers) < 1 or args.timeout <= 0:
        parser.error("Duplications, workers and timeout must be positive.")
    tasks = load_json_benchmark(args.benchmark)
    if len(tasks) != 65 or {int(t.id) for t in tasks} != set(range(1, 66)):
        parser.error("Expected the original 65-task benchmark with IDs 1 through 65.")
    if args.task_ids:
        requested = {int(x) for x in args.task_ids.split(",")}
        if not requested or not requested <= set(range(1, 66)):
            parser.error("Invalid task IDs.")
        tasks = [t for t in tasks if int(t.id) in requested]
    seeds = list(range(args.seed, args.seed + args.duplications))
    model, url, temperature, seed_supported = PRESETS[args.preset]
    extra = (
        {"thinking": {"type": "disabled"}}
        if args.preset == "deepseek"
        else {
            "chat_template_kwargs": {"enable_thinking": False},
            "top_p": 0.95 if args.preset == "gemma" else 1.0,
            "top_k": 64 if args.preset == "gemma" else -1,
            "min_p": 0.0,
            "presence_penalty": 0.0,
            "frequency_penalty": 0.0,
            "repetition_penalty": 1.0,
        }
    )
    config = {
        "model": model,
        "base_url": args.base_url or url,
        "temperature": temperature,
        "max_tokens": 1024,
        "extra_body": extra,
        "timeout": args.timeout,
        "request_seed_supported": seed_supported,
    }
    prompts = load_prompts()
    versions = {}
    for package in ["openai", "python-dotenv"]:
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = "not-installed"
    manifest = {
        "schema_version": "oracle-paired-v1",
        "mock": args.mock,
        "preset": args.preset,
        "benchmark_sha256": hashlib.sha256(args.benchmark.read_bytes()).hexdigest(),
        "task_ids": [int(t.id) for t in tasks],
        "seeds": seeds,
        "planned_pairs": len(tasks) * len(seeds),
        "config": config,
        "max_workers": args.max_workers,
        "client_versions": versions,
        "server_identity": read(args.server_identity) if args.server_identity else None,
        "prompts": asdict(prompts),
        "source_sha256": source_hashes(),
        "protocol": {
            "rounds": 2,
            "decide": False,
            "initial_votes": "generated_once_and_shared",
            "broadcast": "all_assigned_private_facts_verbatim",
            "checkpoint": "isolated_post_broadcast_snapshot_executed_after_both_branches",
            "arm_order": "alternating_by_task_plus_seed_parity",
        },
        "seed_policy": (
            "Matched request seeds for homologous arm calls; assignment seeds 2026..2035 by default. "
            "Provider/batching determinism is not guaranteed."
            if seed_supported
            else "Assignment/run seeds only; NO seed sent to DeepSeek. Generation determinism is not guaranteed."
        ),
    }
    manifest["fingerprint"] = digest(manifest)
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    with (output / ".run.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.error("Another process is already writing this output directory.")
        ensure_manifest(output, manifest)
        if args.mock:
            transport = MockTransport()
        else:
            key = os.environ.get(args.api_key_env) if args.preset == "deepseek" else "EMPTY"
            if not key:
                parser.error(f"Set {args.api_key_env} in the environment before running.")
            transport = LiveTransport(config, key)
        recorder = Recorder(output, transport, manifest["fingerprint"])
        stopped = threading.Event()
        failures = []

        def execute(task, seed):
            if stopped.is_set():
                return None
            try:
                return run_pair(task, seed, recorder, prompts, output)
            except FatalAPIError:
                stopped.set()
                raise

        jobs = [(task, seed) for task in tasks for seed in seeds]
        print(f"{'MOCK ' if args.mock else ''}{model}: {len(jobs)} paired runs; two rounds; no Decide.", flush=True)
        try:
            with ThreadPoolExecutor(max_workers=args.max_workers) as pool:
                futures = {pool.submit(execute, t, s): (t.id, s) for t, s in jobs}
                for done, future in enumerate(as_completed(futures), 1):
                    task_id, seed = futures[future]
                    try:
                        result = future.result()
                        status = "complete" if result else "not_started_after_fatal_error"
                    except Exception as exc:
                        status = type(exc).__name__
                        failures.append({"task_id": task_id, "seed": seed, "error_type": status})
                        if isinstance(exc, FatalAPIError):
                            print(str(exc), flush=True)
                    print(f"[{done}/{len(jobs)}] task={task_id} seed={seed} {status}", flush=True)
        finally:
            write(output / "latest_failures.json", failures)
            from .analyze import analyze

            summary = analyze(output)
        return 0 if summary["complete_pairs"] == len(jobs) and not failures else 1


if __name__ == "__main__":
    raise SystemExit(main())
