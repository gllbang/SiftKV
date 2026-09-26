#!/usr/bin/env python
"""Validate external inputs and freeze the E1-E8 experiment manifest."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUTPUT_ROOT = Path(
    os.environ.get("SIFTKV_OUTPUT_DIR", PROJECT_ROOT.parent / "siftkv-results")
)
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from siftkv.benchmarks.experiment_manifest import generate_manifest, load_spec, verify_manifest


def repository_path(value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else PROJECT_ROOT / path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=OUTPUT_ROOT / "manifest.json")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    spec = load_spec()
    missing = []
    for value in sorted(set(spec["models"].values())):
        path = repository_path(str(value))
        if not path.is_dir():
            missing.append(path)
    for config in spec["datasets"].values():
        path = repository_path(str(config["path"]))
        if not path.is_file():
            missing.append(path)
    if missing:
        formatted = "\n".join(f"  {path}" for path in missing)
        raise FileNotFoundError(f"required experiment inputs are missing:\n{formatted}")

    manifest = generate_manifest()
    verify_manifest(manifest)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(args.output.suffix + ".tmp")
    temporary.write_text(json.dumps(manifest, indent=2) + "\n")
    temporary.replace(args.output)
    print(json.dumps({
        "manifest": str(args.output),
        "manifest_hash": manifest["manifest_hash"],
        "task_count": manifest["task_count"],
    }, sort_keys=True))


if __name__ == "__main__":
    main()
