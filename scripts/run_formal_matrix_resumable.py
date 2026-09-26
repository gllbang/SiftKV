#!/usr/bin/env python
"""Run the formal E1-E8 manifest with resumable GPU tasks."""

from __future__ import annotations

import argparse
import fcntl
import json
import os
import queue
import subprocess
import sys
import threading
import time
from collections import Counter, defaultdict
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUTPUT_ROOT = Path(
    os.environ.get("SIFTKV_OUTPUT_DIR", PROJECT_ROOT.parent / "siftkv-results")
)
DEFAULT_MANIFEST = OUTPUT_ROOT / "manifest.json"
DEFAULT_RESULTS = OUTPUT_ROOT / "results"
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from siftkv.benchmarks.experiment_manifest import load_spec, verify_manifest
from siftkv.benchmarks.run_experiment_manifest import (
    GPU_KINDS,
    ManifestRunner,
    atomic_json,
    paired_task_sort_key,
    pairing_hash,
    select_tasks,
    validate_resource_outcome,
    validate_task_output,
    wait_for_gpu_idle,
)


def default_gpus() -> list[int]:
    value = os.environ.get(
        "SIFTKV_EXPERIMENT_GPUS",
        os.environ.get("SIFTKV_EXPERIMENT_GPU", "0"),
    )
    return [int(item) for item in value.replace(",", " ").split()]


def gpu_inventory() -> dict[int, dict]:
    result = subprocess.run([
        "nvidia-smi",
        "--query-gpu=index,name,memory.used,memory.total",
        "--format=csv,noheader,nounits",
    ], check=True, capture_output=True, text=True)
    inventory = {}
    for line in result.stdout.splitlines():
        index, name, used, total = (part.strip() for part in line.split(",", 3))
        inventory[int(index)] = {
            "name": name,
            "memory_used_mb": int(used),
            "memory_total_mb": int(total),
        }
    return inventory


def load_affinity(path: Path, manifest_hash: str) -> dict:
    if not path.is_file():
        return {"schema_version": 1, "manifest_hash": manifest_hash, "pairs": {}}
    payload = json.loads(path.read_text())
    if payload.get("schema_version") != 1:
        raise ValueError("unsupported pair affinity schema")
    if payload.get("manifest_hash") != manifest_hash:
        raise ValueError("pair affinity belongs to a different manifest")
    if not isinstance(payload.get("pairs"), dict):
        raise ValueError("pair affinity mapping is invalid")
    return payload


def recover_affinity_from_status(manifest: dict, status: dict, affinity: dict) -> None:
    task_by_id = {task["task_id"]: task for task in manifest["tasks"]}
    for task_id, entry in status.get("tasks", {}).items():
        task = task_by_id.get(task_id)
        gpu = entry.get("physical_gpu")
        if task is None or task["config"]["kind"] not in GPU_KINDS or gpu is None:
            continue
        pair = pairing_hash(task)
        existing = affinity["pairs"].get(pair)
        if existing is not None and existing["physical_gpu"] != gpu:
            raise ValueError(
                f"pair {pair} has conflicting GPU history: "
                f"{existing['physical_gpu']} versus {gpu}"
            )
        affinity["pairs"][pair] = {
            "physical_gpu": gpu,
            "assigned_at": existing.get("assigned_at", entry.get("started_at", 0))
            if existing else entry.get("started_at", 0),
        }


def reconcile_orphan_artifacts(runner: ManifestRunner, tasks: list[dict]) -> int:
    """Recover valid outputs written just before an interrupted status update."""
    recovered = 0
    source_hash = runner.manifest["source_snapshot"]["sha256"]
    for task in tasks:
        entry = runner.status.get("tasks", {}).get(task["task_id"], {})
        if entry.get("state") in {"succeeded", "resource_exhausted"}:
            continue
        artifact = runner.artifact_path(task)
        if not artifact.is_file():
            continue
        try:
            payload = json.loads(artifact.read_text())
            physical_gpu = entry.get("physical_gpu")
            if task["config"]["kind"] in GPU_KINDS and physical_gpu is None:
                physical_gpu = payload.get("physical_gpu")
                if physical_gpu is None:
                    visible = payload.get("cuda_visible_devices")
                    physical_gpu = int(visible) if visible is not None else None
            task_with_source = {**task, "source_snapshot_hash": source_hash}
            if payload.get("outcome") == "resource_exhausted":
                validate_resource_outcome(task_with_source, artifact, physical_gpu)
                state = "resource_exhausted"
            else:
                validate_task_output(task_with_source, artifact, physical_gpu)
                state = "succeeded"
        except Exception:
            continue
        runner.update_status(
            task["task_id"],
            state=state,
            physical_gpu=physical_gpu,
            artifact=str(artifact),
            error=None,
            recovered_from_artifact=True,
            recovered_at=time.time(),
        )
        recovered += 1
    return recovered


def phase_for(task: dict, selected_groups: set[str]) -> str:
    candidates = selected_groups.intersection(task["groups"])
    if not candidates:
        candidates = set(task["groups"])
    return min(candidates, key=lambda value: int(value[1:]))




def parse_args() -> argparse.Namespace:
    execution = load_spec()["execution"]
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS)
    parser.add_argument("--gpus", nargs="+", type=int, default=default_gpus())
    parser.add_argument("--groups", nargs="+")
    parser.add_argument("--task-ids", nargs="+")
    parser.add_argument(
        "--timeout-s", type=int, default=int(execution["task_timeout_s"])
    )
    parser.add_argument(
        "--max-retries", type=int, default=int(execution["max_retries"])
    )
    parser.add_argument(
        "--gpu-idle-threshold-mb",
        type=int,
        default=int(execution["gpu_idle_threshold_mb"]),
    )
    parser.add_argument(
        "--gpu-wait-timeout-s",
        type=float,
        default=float(execution["gpu_wait_timeout_s"]),
    )
    parser.add_argument("--max-pairs", type=int)
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not args.gpus or len(args.gpus) != len(set(args.gpus)):
        raise ValueError("--gpus must contain one or more unique physical GPU IDs")
    if not 0 <= args.max_retries <= 2:
        raise ValueError("--max-retries must be between zero and two")
    if args.timeout_s <= 0 or args.gpu_wait_timeout_s < 0:
        raise ValueError("timeouts must be positive (GPU wait may be zero)")
    if args.gpu_idle_threshold_mb < 0:
        raise ValueError("--gpu-idle-threshold-mb must be non-negative")
    if args.max_pairs is not None and args.max_pairs <= 0:
        raise ValueError("--max-pairs must be positive")
    inventory = gpu_inventory()
    missing_gpus = sorted(set(args.gpus) - set(inventory))
    if missing_gpus:
        raise ValueError(f"unknown physical GPU IDs: {missing_gpus}")
    selected_models = {inventory[gpu]["name"] for gpu in args.gpus}
    required_gpu_name = str(load_spec()["hardware"]["gpu_name_contains"])
    if len(selected_models) != 1 or not all(
        required_gpu_name in name for name in selected_models
    ):
        raise ValueError(
            f"formal GPUs must be homogeneous {required_gpu_name} cards: "
            f"{selected_models}"
        )

    manifest = json.loads(args.manifest.read_text())
    verify_manifest(manifest)
    if manifest.get("scope") != "formal":
        raise ValueError("runner requires a formal manifest")
    known_groups = set(manifest["groups"])
    selected_groups = set(args.groups) if args.groups else known_groups
    unknown_groups = selected_groups - known_groups
    if unknown_groups:
        raise ValueError(f"unknown groups: {sorted(unknown_groups)}")
    requested_ids = set(args.task_ids) if args.task_ids else None
    if requested_ids:
        unknown_ids = requested_ids - {task["task_id"] for task in manifest["tasks"]}
        if unknown_ids:
            raise ValueError(f"unknown task IDs: {sorted(unknown_ids)}")
    tasks = select_tasks(manifest, selected_groups, requested_ids)

    pair_units: dict[tuple[str, str], list[dict]] = defaultdict(list)
    derived_by_phase: dict[str, list[dict]] = defaultdict(list)
    for task in tasks:
        phase = phase_for(task, selected_groups)
        if task["config"]["kind"] in GPU_KINDS:
            pair_units[(phase, pairing_hash(task))].append(task)
        elif task["config"]["kind"] == "accuracy":
            derived_by_phase[phase].append(task)
        else:
            raise ValueError(f"unsupported task kind: {task['config']['kind']}")

    phase_units: dict[str, list[tuple[str, list[dict]]]] = defaultdict(list)
    for (phase, pair), unit_tasks in pair_units.items():
        phase_units[phase].append((pair, sorted(unit_tasks, key=paired_task_sort_key)))
    for units in phase_units.values():
        units.sort(key=lambda item: item[0])

    status_path = args.results_dir / "status.json"
    status = json.loads(status_path.read_text()) if status_path.is_file() else {"tasks": {}}
    if status.get("tasks") and status.get("manifest_hash") != manifest["manifest_hash"]:
        raise ValueError("status belongs to a different manifest")
    affinity_path = args.results_dir / "pair_gpu_affinity.json"
    affinity = load_affinity(affinity_path, manifest["manifest_hash"])
    recover_affinity_from_status(manifest, status, affinity)
    active_gpu_set = set(args.gpus)
    deferred_pair_set = {
        pair for _, pair in pair_units
        if pair in affinity["pairs"]
        and affinity["pairs"][pair]["physical_gpu"] not in active_gpu_set
    }
    selected_pair_set = {pair for _, pair in pair_units}
    runnable_pair_count = len(selected_pair_set - deferred_pair_set)
    preview = {
        "manifest_hash": manifest["manifest_hash"],
        "selected_tasks": len(tasks),
        "selected_pairs": len(selected_pair_set),
        "runnable_pairs": runnable_pair_count,
        "deferred_pairs": len(deferred_pair_set),
        "selected_gpus": args.gpus,
        "gpu_inventory": {str(gpu): inventory[gpu] for gpu in args.gpus},
        "phases": {
            phase: sum(len(unit) for _, unit in phase_units.get(phase, []))
            + len(derived_by_phase.get(phase, []))
            for phase in sorted(selected_groups, key=lambda value: int(value[1:]))
        },
    }
    if args.dry_run:
        print(json.dumps(preview, sort_keys=True))
        return

    args.results_dir.mkdir(parents=True, exist_ok=True)
    lock_handle = (args.results_dir / "runner.lock").open("w")
    try:
        fcntl.flock(lock_handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError as error:
        raise RuntimeError(f"another formal runner is active in {args.results_dir}") from error

    for gpu in args.gpus:
        used_mb = wait_for_gpu_idle(
            gpu,
            threshold_mb=args.gpu_idle_threshold_mb,
            timeout_s=args.gpu_wait_timeout_s,
        )
        if used_mb > args.gpu_idle_threshold_mb:
            raise RuntimeError(
                f"GPU{gpu} is occupied ({used_mb} MiB); refusing to interfere"
            )

    os.environ["SIFTKV_ALLOWED_PHYSICAL_GPUS"] = ",".join(
        str(gpu) for gpu in args.gpus
    )

    runner = ManifestRunner(
        manifest,
        args.results_dir,
        timeout_s=args.timeout_s,
        max_retries=args.max_retries,
    )
    recovered_artifacts = reconcile_orphan_artifacts(runner, manifest["tasks"])
    recover_affinity_from_status(manifest, runner.status, affinity)
    atomic_json(affinity_path, affinity)
    deferred_pair_set = {
        pair for pair in selected_pair_set
        if pair in affinity["pairs"]
        and affinity["pairs"][pair]["physical_gpu"] not in active_gpu_set
    }
    preview["deferred_pairs"] = len(deferred_pair_set)
    preview["runnable_pairs"] = len(selected_pair_set - deferred_pair_set)
    affinity_lock = threading.Lock()
    failures: list[str] = []
    failure_lock = threading.Lock()
    claimed_pairs = 0

    try:
        for phase in sorted(selected_groups, key=lambda value: int(value[1:])):
            units = [
                unit for unit in phase_units.get(phase, [])
                if unit[0] not in deferred_pair_set
            ]
            if args.max_pairs is not None:
                remaining = max(args.max_pairs - claimed_pairs, 0)
                units = units[:remaining]
            bound_units: dict[int, list[tuple[str, list[dict]]]] = {
                gpu: [] for gpu in args.gpus
            }
            unbound_units = []
            for pair, unit_tasks in units:
                existing = affinity["pairs"].get(pair)
                if existing is None:
                    unbound_units.append((pair, unit_tasks))
                elif existing["physical_gpu"] in active_gpu_set:
                    bound_units[existing["physical_gpu"]].append(
                        (pair, unit_tasks)
                    )
            bound: dict[int, queue.Queue] = {
                gpu: queue.Queue() for gpu in args.gpus
            }
            for gpu, gpu_units in bound_units.items():
                for unit in gpu_units:
                    bound[gpu].put(unit)
            unbound: queue.Queue = queue.Queue()
            for unit in unbound_units:
                unbound.put(unit)

            def worker(physical_gpu: int) -> None:
                nonlocal claimed_pairs
                while not runner.stop_event.is_set():
                    try:
                        pair, unit_tasks = bound[physical_gpu].get_nowait()
                    except queue.Empty:
                        try:
                            pair, unit_tasks = unbound.get_nowait()
                        except queue.Empty:
                            return
                        with affinity_lock:
                            affinity["pairs"][pair] = {
                                "physical_gpu": physical_gpu,
                                "assigned_at": time.time(),
                            }
                            atomic_json(affinity_path, affinity)
                            claimed_pairs += 1
                    else:
                        with affinity_lock:
                            claimed_pairs += 1
                    for task in unit_tasks:
                        if runner.stop_event.is_set():
                            return
                        success = runner.run_gpu_task(task, physical_gpu)
                        if not success:
                            with failure_lock:
                                if runner.status["tasks"].get(
                                    task["task_id"], {}
                                ).get("state") not in {
                                    "succeeded", "resource_exhausted"
                                }:
                                    failures.append(task["task_id"])

            threads = [
                threading.Thread(target=worker, args=(gpu,), name=f"{phase}-gpu{gpu}")
                for gpu in args.gpus
            ]
            for thread in threads:
                thread.start()
            for thread in threads:
                thread.join()

            for task in derived_by_phase.get(phase, []):
                if not runner.run_accuracy_task(task):
                    failures.append(task["task_id"])
            if args.max_pairs is not None and claimed_pairs >= args.max_pairs:
                break
    except KeyboardInterrupt:
        runner.cancel()
        raise SystemExit(130)

    states = Counter(
        entry.get("state", "unknown") for entry in runner.status.get("tasks", {}).values()
    )
    print(json.dumps({
        **preview,
        "status_states": dict(states),
        "failures_this_invocation": sorted(set(failures)),
        "recovered_artifacts": recovered_artifacts,
    }, sort_keys=True))
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
