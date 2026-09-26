#!/usr/bin/env python
"""Summarize formal experiment progress without changing runner state."""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections import Counter
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUTPUT_ROOT = Path(
    os.environ.get("SIFTKV_OUTPUT_DIR", PROJECT_ROOT.parent / "siftkv-results")
)
DEFAULT_MANIFEST = OUTPUT_ROOT / "manifest.json"
DEFAULT_RESULTS = OUTPUT_ROOT / "results"
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from siftkv.benchmarks.experiment_manifest import verify_manifest


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    manifest = json.loads(args.manifest.read_text())
    verify_manifest(manifest)
    status_path = args.results_dir / "status.json"
    status = json.loads(status_path.read_text()) if status_path.is_file() else {"tasks": {}}
    if status.get("tasks") and status.get("manifest_hash") != manifest["manifest_hash"]:
        raise ValueError("status belongs to a different manifest")
    task_status = status.get("tasks", {})
    overall = Counter(task_status.get(task["task_id"], {}).get("state", "pending") for task in manifest["tasks"])
    groups = {}
    for group in manifest["groups"]:
        group_tasks = [task for task in manifest["tasks"] if group in task["groups"]]
        groups[group] = dict(Counter(
            task_status.get(task["task_id"], {}).get("state", "pending")
            for task in group_tasks
        ))
    running = [
        {
            "task_id": task_id,
            "physical_gpu": entry.get("physical_gpu"),
            "elapsed_s": max(0.0, __import__("time").time() - entry.get("started_at", 0)),
        }
        for task_id, entry in task_status.items() if entry.get("state") == "running"
    ]
    affinity_path = args.results_dir / "pair_gpu_affinity.json"
    affinity = json.loads(affinity_path.read_text()) if affinity_path.is_file() else {"pairs": {}}
    if affinity.get("pairs") and affinity.get("manifest_hash") != manifest["manifest_hash"]:
        raise ValueError("pair affinity belongs to a different manifest")
    print(json.dumps({
        "manifest_hash": manifest["manifest_hash"],
        "unique_tasks": manifest["task_count"],
        "overall": dict(overall),
        "groups": groups,
        "running": running,
        "affinity_pairs": len(affinity.get("pairs", {})),
    }, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
