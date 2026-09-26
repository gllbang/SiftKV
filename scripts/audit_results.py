#!/usr/bin/env python
"""Audit result completeness, artifacts, and same-GPU pairing."""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections import Counter, defaultdict
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUTPUT_ROOT = Path(
    os.environ.get("SIFTKV_OUTPUT_DIR", PROJECT_ROOT.parent / "siftkv-results")
)
DEFAULT_MANIFEST = OUTPUT_ROOT / "manifest.json"
DEFAULT_RESULTS = OUTPUT_ROOT / "results"
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from siftkv.benchmarks.experiment_manifest import verify_manifest
from siftkv.benchmarks.run_experiment_manifest import (
    GPU_KINDS,
    pairing_hash,
    validate_resource_outcome,
    validate_task_output,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS)
    parser.add_argument("--output", type=Path)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    manifest = json.loads(args.manifest.read_text())
    verify_manifest(manifest)
    if manifest.get("scope") != "formal":
        raise ValueError("audit requires a formal manifest")
    status_path = args.results_dir / "status.json"
    status = json.loads(status_path.read_text()) if status_path.is_file() else {"tasks": {}}
    affinity_path = args.results_dir / "pair_gpu_affinity.json"
    affinity = json.loads(affinity_path.read_text()) if affinity_path.is_file() else {"pairs": {}}
    if status.get("tasks") and status.get("manifest_hash") != manifest["manifest_hash"]:
        raise ValueError("status belongs to a different manifest")
    if affinity.get("pairs") and affinity.get("manifest_hash") != manifest["manifest_hash"]:
        raise ValueError("pair affinity belongs to a different manifest")
    task_ids = {task["task_id"] for task in manifest["tasks"]}
    unexpected_status_tasks = sorted(set(status.get("tasks", {})) - task_ids)
    valid = []
    invalid = {}
    states = Counter()
    pair_gpus: dict[str, set[int]] = defaultdict(set)
    for task in manifest["tasks"]:
        task_id = task["task_id"]
        entry = status.get("tasks", {}).get(task_id, {})
        state = entry.get("state", "missing")
        states[state] += 1
        if task["config"]["kind"] in GPU_KINDS and entry.get("physical_gpu") is not None:
            pair_gpus[pairing_hash(task)].add(entry["physical_gpu"])
        if state not in {"succeeded", "resource_exhausted"}:
            continue
        artifact = args.results_dir / "artifacts" / f"{task_id}.json"
        task_with_source = {
            **task,
            "source_snapshot_hash": manifest["source_snapshot"]["sha256"],
        }
        try:
            validator = validate_task_output if state == "succeeded" else validate_resource_outcome
            validator(task_with_source, artifact, entry.get("physical_gpu"))
            valid.append(task_id)
        except Exception as error:
            invalid[task_id] = f"{type(error).__name__}: {error}"

    affinity_mismatches = {}
    for pair, gpus in pair_gpus.items():
        expected = affinity.get("pairs", {}).get(pair, {}).get("physical_gpu")
        if len(gpus) != 1 or expected not in gpus:
            affinity_mismatches[pair] = {
                "status_gpus": sorted(gpus),
                "affinity_gpu": expected,
            }
    manifest_pairs = {
        pairing_hash(task) for task in manifest["tasks"]
        if task["config"]["kind"] in GPU_KINDS
    }
    unexpected_affinity_pairs = sorted(set(affinity.get("pairs", {})) - manifest_pairs)
    complete = (
        len(valid) == manifest["task_count"]
        and not invalid
        and not affinity_mismatches
        and not unexpected_status_tasks
        and not unexpected_affinity_pairs
    )
    report = {
        "schema_version": 1,
        "manifest_hash": manifest["manifest_hash"],
        "ready_for_analysis": complete,
        "expected_tasks": manifest["task_count"],
        "valid_tasks": len(valid),
        "states": dict(states),
        "invalid_artifacts": invalid,
        "pair_affinity_mismatches": affinity_mismatches,
        "unexpected_status_tasks": unexpected_status_tasks,
        "unexpected_affinity_pairs": unexpected_affinity_pairs,
    }
    output = args.output or args.results_dir / "audit.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(json.dumps(report, sort_keys=True))
    if not complete:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
