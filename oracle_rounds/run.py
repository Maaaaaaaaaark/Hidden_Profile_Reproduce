"""Continue existing Oracle runs to rounds 3, 5, 10 and 15, without changing source runs."""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import fcntl
import importlib.metadata
from pathlib import Path
import os
import threading

from hiddenbench.benchmark import load_json_benchmark
from oracle_experiment.client import LiveTransport, MockTransport, Recorder, FatalAPIError, digest, read, write
from .source import load_sources, sha_file
from .protocol import extend_pair, CHECKPOINTS

ROOT = Path(__file__).resolve().parents[1]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preset", choices=["qwen", "gemma", "deepseek"], required=True)
    parser.add_argument("--source-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--benchmark", type=Path, default=ROOT / "data/benchmark.json")
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--duplications", type=int, default=10)
    parser.add_argument("--task-ids")
    parser.add_argument("--max-workers", type=int)
    parser.add_argument("--base-url")
    parser.add_argument("--server-identity", type=Path)
    parser.add_argument("--api-key-env", default="DEEPSEEK_API_KEY")
    parser.add_argument("--mock", action="store_true")
    parser.add_argument(
        "--preflight", action="store_true", help="Read-only source validation; no server/API calls or output writes."
    )
    args = parser.parse_args(argv)
    if args.duplications < 1 or args.max_workers is not None and args.max_workers < 1:
        parser.error("Duplications and max-workers must be positive.")
    source_dir = args.source_dir.resolve()
    if not args.preflight and args.output_dir is None:
        parser.error("--output-dir is required unless --preflight is used.")
    if args.output_dir:
        output = args.output_dir.resolve()
        if output == source_dir or output.is_relative_to(source_dir) or source_dir.is_relative_to(output):
            parser.error("Continuation output must be a separate directory, not nested with the source.")
    tasks = load_json_benchmark(args.benchmark)
    if len(tasks) != 65 or {int(t.id) for t in tasks} != set(range(1, 66)):
        parser.error("Expected the original 65-task benchmark.")
    if args.task_ids:
        requested = {int(x) for x in args.task_ids.split(",")}
        if not requested or not requested <= set(range(1, 66)):
            parser.error("Invalid task IDs.")
        tasks = [t for t in tasks if int(t.id) in requested]
    seeds = list(range(args.seed, args.seed + args.duplications))
    source, prompts, bundles = load_sources(source_dir, args.preset, tasks, seeds, args.mock)
    if sha_file(args.benchmark) != source["benchmark_sha256"]:
        parser.error("Benchmark differs from the source experiment.")
    for name, expected in source["source_sha256"].items():
        if not (ROOT / name).is_file() or sha_file(ROOT / name) != expected:
            parser.error("Source code changed since the two-round experiment: " + name)
    versions = {p: importlib.metadata.version(p) for p in ["openai", "python-dotenv"]}
    if versions != source["client_versions"]:
        parser.error("Client package versions differ from the source; use its original environment.")
    print(f"Source verified: {len(tasks)} tasks x {len(seeds)} seeds = {len(bundles)} complete pairs.", flush=True)
    if args.preflight:
        print("Read-only preflight passed. No model calls were made.", flush=True)
        return 0
    server = read(args.server_identity) if args.server_identity else None
    if not args.mock and args.preset != "deepseek" and (server is None or server != source["server_identity"]):
        parser.error("Local model serving identity must match the source (snapshot, versions and serving settings).")
    config = dict(source["config"])
    if args.base_url:
        config["base_url"] = args.base_url
    workers = args.max_workers or source["max_workers"]
    module_paths = sorted((ROOT / "oracle_rounds").glob("*.py")) + sorted(
        (ROOT / "oracle_rounds/scripts").glob("*.slurm")
    )
    manifest = {
        "schema_version": "oracle-rounds-v1",
        "preset": args.preset,
        "mock": args.mock,
        "source_manifest": source,
        "source_fingerprint": source["fingerprint"],
        "source_bundle_hashes": {name: digest(bundle) for name, bundle in sorted(bundles.items())},
        "source_sha256": {str(p.relative_to(ROOT)): sha_file(p) for p in module_paths},
        "task_ids": [int(t.id) for t in tasks],
        "seeds": seeds,
        "planned_pairs": len(bundles),
        "config": config,
        "max_workers": workers,
        "server_identity": server,
        "client_versions": versions,
        "checkpoints": list(CHECKPOINTS),
        "max_round": 15,
        "decide": False,
        "checkpoint_policy": "isolated snapshots; all vote calls occur after discussion round 15",
        "source_access": "read_only; exact two-round histories restored and hashed; no resampling",
        "seed_policy": source["seed_policy"],
    }
    manifest["fingerprint"] = digest(manifest)
    output.mkdir(parents=True, exist_ok=True)
    with (output / ".run.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.error("Another continuation writer already owns this output directory.")
        path = output / "manifest.json"
        if path.exists():
            if read(path) != manifest:
                parser.error(
                    "Frozen continuation manifest changed. Restore its settings/code/source or use a new output directory."
                )
        elif (output / "calls").exists() or (output / "pairs").exists():
            parser.error("Existing data has no manifest; refusing to mix results.")
        else:
            write(path, manifest)
        if args.mock:
            transport = MockTransport()
        else:
            key = os.environ.get(args.api_key_env) if args.preset == "deepseek" else "EMPTY"
            if not key:
                parser.error("Set " + args.api_key_env + " before submitting.")
            transport = LiveTransport(config, key)
        recorder = Recorder(output, transport, manifest["fingerprint"])
        stopped = threading.Event()
        failures = []

        def execute(bundle):
            if stopped.is_set():
                return None
            try:
                return extend_pair(bundle, recorder, prompts, output)
            except FatalAPIError:
                stopped.set()
                raise

        try:
            with ThreadPoolExecutor(max_workers=workers) as pool:
                futures = {pool.submit(execute, bundle): pair_id for pair_id, bundle in bundles.items()}
                for count, future in enumerate(as_completed(futures), 1):
                    pair_id = futures[future]
                    try:
                        result = future.result()
                        status = "complete" if result else "not_started_after_fatal_error"
                    except Exception as exc:
                        status = type(exc).__name__
                        failures.append({"pair_id": pair_id, "error_type": status})
                        if isinstance(exc, FatalAPIError):
                            print(str(exc), flush=True)
                    print(f"[{count}/{len(bundles)}] {pair_id}: {status}", flush=True)
        finally:
            write(output / "latest_failures.json", failures)
            from .analyze import analyze

            summary = analyze(output)
        return 0 if summary["complete_pairs"] == len(bundles) and not failures else 1


if __name__ == "__main__":
    raise SystemExit(main())
