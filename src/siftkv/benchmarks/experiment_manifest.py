#!/usr/bin/env python
"""Generate immutable, de-duplicated E1-E8 experiment manifests."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml

from siftkv.benchmarks.benchmark_metadata import stable_config_hash


PROJECT_ROOT = Path(__file__).resolve().parents[3]
SPEC_PATH = PROJECT_ROOT / "configs" / "spec.yaml"


def load_spec(path: Path = SPEC_PATH) -> dict[str, Any]:
    payload = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"invalid experiment specification: {path}")
    return payload


SPEC = load_spec()
COMMON = SPEC["common"]
EXPERIMENTS = SPEC["experiments"]
MODEL_PATHS = SPEC["models"]
DATASETS = {
    name: (Path(config["path"]), int(config["rows"]))
    for name, config in SPEC["datasets"].items()
}
GENERATOR = str(MODEL_PATHS["generator_1p5b"])
VERIFIER = str(MODEL_PATHS["verifier_7b"])
GENERATOR_7B = str(MODEL_PATHS["generator_7b"])
VERIFIER_1P5B = str(MODEL_PATHS["verifier_1p5b"])
MODEL_PAIRS = tuple(
    (
        str(MODEL_PATHS[SPEC["model_regimes"][name]["generator"]]),
        str(MODEL_PATHS[SPEC["model_regimes"][name]["verifier"]]),
        name,
    )
    for name in EXPERIMENTS["E3"]["regimes"]
)
MODEL_MEMORY_BY_REGIME = {
    name: (float(config["generator_memory"]), float(config["verifier_memory"]))
    for name, config in SPEC["model_regimes"].items()
}
MODEL_WORKSPACE_MB_BY_REGIME = {
    name: int(config["workspace_mb"])
    for name, config in SPEC["model_regimes"].items()
}
N_VALUES = tuple(map(int, EXPERIMENTS["E1"]["budgets"]))
E3_N_VALUES = tuple(map(int, EXPERIMENTS["E3"]["budgets"]))
E6_N_VALUES = tuple(map(int, EXPERIMENTS["E6"]["budgets"]))
E8_CELL_COUNT = int(EXPERIMENTS["E8"]["cell_count"])
E8_CELL_SHARDS = tuple(
    tuple(range(offset, E8_CELL_COUNT, int(EXPERIMENTS["E8"]["shards"])))
    for offset in range(int(EXPERIMENTS["E8"]["shards"]))
)
LMCACHE_WAVE_TOKEN_CAPACITY = int(COMMON["lmcache_wave_token_capacity"])
SEEDS = tuple(map(int, COMMON["seeds"]))
E1_METHODS = tuple(EXPERIMENTS["E1"]["methods"])
SEARCHES = tuple(EXPERIMENTS["E2"]["searches"])
ABLATIONS = tuple(EXPERIMENTS["E6"]["methods"])
SOURCE_SUFFIXES = {
    ".py", ".cu", ".cuh", ".cpp", ".h", ".hpp", ".ini", ".toml",
    ".yaml", ".yml", ".sh",
}
SOURCE_EXCLUDED_PARTS = {
    "__pycache__",
    ".git",
    ".venv",
    ".cache",
    ".pytest_cache",
    ".torch_extensions",
    "artifacts",
    "checkpoints",
    "data",
    "logs",
    "results",
    "runtime",
}

GROUPS = {
    "E1": "Main E2E performance across five systems",
    "E2": "Search-algorithm generalization",
    "E3": "Model-pair generalization and Amdahl boundary",
    "E4": "Top-1, Pass@k, and compute Pareto evaluation",
    "E5": "Depth, beam width, and reuse scaling",
    "E6": "Mechanism ablations",
    "E7": "Resource and capacity sensitivity",
    "E8": "Verifier continuation and KV-path microbenchmark",
}

def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def source_snapshot(root: Path = PROJECT_ROOT) -> dict[str, Any]:
    files = []
    for directory, names, filenames in os.walk(root, topdown=True):
        directory_path = Path(directory)
        at_root = directory_path == root
        names[:] = sorted(
            name for name in names
            if name not in SOURCE_EXCLUDED_PARTS
            and not (at_root and name.startswith("tmp"))
            and not (at_root and name.startswith("torchinductor_"))
        )
        files.extend(
            directory_path / name
            for name in filenames
            if (directory_path / name).suffix in SOURCE_SUFFIXES
        )
    files.sort()
    digest = hashlib.sha256()
    for path in files:
        relative = path.relative_to(root).as_posix().encode("utf-8")
        content = path.read_bytes()
        digest.update(len(relative).to_bytes(8, "big"))
        digest.update(relative)
        digest.update(len(content).to_bytes(8, "big"))
        digest.update(content)
    return {"sha256": digest.hexdigest(), "file_count": len(files)}


def repository_path(path: Path) -> Path:
    return path if path.is_absolute() else PROJECT_ROOT / path


@lru_cache(maxsize=None)
def load_dataset_rows(name: str) -> tuple[dict[str, Any], ...]:
    path, expected = DATASETS[name]
    rows = [
        json.loads(line)
        for line in repository_path(path).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if len(rows) != expected:
        raise ValueError(f"{name} has {len(rows)} rows; expected {expected}")
    required = {"id", "question", "answer"}
    for index, row in enumerate(rows):
        missing = required - row.keys()
        if missing:
            raise ValueError(f"{name} row {index} is missing {sorted(missing)}")
    if len({str(row["id"]) for row in rows}) != len(rows):
        raise ValueError(f"{name} contains duplicate problem IDs")
    return tuple(rows)


@dataclass
class TaskBuilder:
    tasks: dict[str, dict]

    def add(
        self,
        group: str,
        config: dict,
        *,
        purpose: str,
        allowed_outcomes: tuple[str, ...] = ("success",),
    ) -> str:
        if not allowed_outcomes or not set(allowed_outcomes) <= {
            "success", "resource_exhausted"
        }:
            raise ValueError("unknown or empty allowed outcome set")
        task_hash = stable_config_hash(config)
        task_id = f"{config['kind']}-{task_hash.split(':', 1)[1][:20]}"
        existing = self.tasks.get(task_id)
        if existing is None:
            self.tasks[task_id] = {
                "task_id": task_id,
                "task_hash": task_hash,
                "groups": [group],
                "purposes": [purpose],
                "allowed_outcomes": list(allowed_outcomes),
                "config": config,
            }
        else:
            if existing["config"] != config:
                raise AssertionError(f"task hash collision: {task_id}")
            if group not in existing["groups"]:
                existing["groups"].append(group)
            if purpose not in existing["purposes"]:
                existing["purposes"].append(purpose)
            existing["allowed_outcomes"] = sorted(
                set(existing["allowed_outcomes"]) & set(allowed_outcomes)
            )
            if not existing["allowed_outcomes"]:
                raise ValueError("reused task has incompatible allowed outcomes")
        return task_id


def e2e_config(
    dataset: str,
    problem_index: int,
    *,
    mode: str,
    approach: str = "beam_search",
    n: int = 128,
    seed: int = int(SEEDS[0]),
    beam_width: int = int(COMMON["beam_width"]),
    iterations: int = int(COMMON["iterations"]),
    max_tokens: int = int(COMMON["max_tokens"]),
    arena_pages: int = int(COMMON["arena_pages"]),
    wave_token_capacity: int = int(COMMON["wave_token_capacity"]),
    workspace_mb: int | None = None,
    lmcache_capacity_gb: float = float(COMMON["lmcache_capacity_gb"]),
    continuation_payload_budget_gb: float = float(
        COMMON["continuation_payload_budget_gb"]
    ),
    stop: str | None = COMMON["stop"],
    generator: str = GENERATOR,
    verifier: str = VERIFIER,
    model_regime: str = "verifier_heavy",
    exact_first_materialization: str | None = None,
    generator_memory: float | None = None,
) -> dict:
    rows = load_dataset_rows(dataset)
    row = rows[problem_index]
    try:
        default_generator_memory, verifier_memory = MODEL_MEMORY_BY_REGIME[
            model_regime
        ]
        default_workspace_mb = MODEL_WORKSPACE_MB_BY_REGIME[model_regime]
    except KeyError as exc:
        raise ValueError(f"unknown model regime: {model_regime}") from exc
    if workspace_mb is None:
        workspace_mb = default_workspace_mb
    if generator_memory is None:
        generator_memory = default_generator_memory
    if not 0 < generator_memory <= 1:
        raise ValueError("generator memory fraction must be in (0, 1]")
    if exact_first_materialization is None:
        exact_first_materialization = (
            "token_only" if verifier == VERIFIER_1P5B else "kv"
        )
    if mode == "lmcache":
        wave_token_capacity = min(
            wave_token_capacity, LMCACHE_WAVE_TOKEN_CAPACITY
        )
    return {
        "kind": "e2e",
        "dataset": dataset,
        "dataset_path": DATASETS[dataset][0].as_posix(),
        "problem_index": problem_index,
        "problem_id": str(row["id"]),
        "mode": mode,
        "approach": approach,
        "n": n,
        "beam_width": beam_width,
        "iterations": iterations,
        "max_tokens": max_tokens,
        "temperature": float(COMMON["temperature"]),
        "top_p": float(COMMON["top_p"]),
        "stop": stop,
        "agg_strategy": str(COMMON["aggregation"]),
        "batch_size": int(COMMON["batch_size"]),
        "lookahead": int(COMMON["lookahead"]),
        "seed": seed,
        "generator": generator,
        "verifier": verifier,
        "model_regime": model_regime,
        "generator_memory": generator_memory,
        "verifier_memory": verifier_memory,
        "full_fasttts": mode != "vllm_tts",
        "formal": True,
        "arena_pages": arena_pages,
        "wave_token_capacity": wave_token_capacity,
        "workspace_mb": workspace_mb,
        "lmcache_capacity_gb": lmcache_capacity_gb,
        "continuation_payload_budget_gb": continuation_payload_budget_gb,
        "exact_refiner": str(COMMON["exact_refiner"]),
        "exact_first_materialization": exact_first_materialization,
    }


@lru_cache(maxsize=None)
def problem_indices(dataset: str) -> range:
    """Return every validated row in the configured dataset."""
    return range(DATASETS[dataset][1])


def add_e1(builder: TaskBuilder) -> None:
    accuracy_datasets = tuple(EXPERIMENTS["E1"]["accuracy_datasets"])
    for dataset in accuracy_datasets:
        for problem_index in problem_indices(dataset):
            for seed in SEEDS:
                for mode in E1_METHODS:
                    for n in N_VALUES:
                        builder.add(
                            "E1",
                            e2e_config(dataset, problem_index, mode=mode, n=n, seed=seed),
                            purpose="E1-A five-method AIME system matrix",
                        )
    for dataset in EXPERIMENTS["E1"]["core_datasets"]:
        for problem_index in problem_indices(dataset):
            for seed in SEEDS:
                for mode in ("baseline", "siftkv"):
                    for n in N_VALUES:
                        builder.add(
                            "E1",
                            e2e_config(dataset, problem_index, mode=mode, n=n, seed=seed),
                            purpose="E1-B all-dataset FastTTS/SiftKV core matrix",
                        )


def add_e2(builder: TaskBuilder) -> None:
    for dataset in EXPERIMENTS["E2"]["datasets"]:
        for problem_index in problem_indices(dataset):
            for seed in SEEDS:
                for approach in SEARCHES:
                    for mode in EXPERIMENTS["E2"]["methods"]:
                        for n in map(int, EXPERIMENTS["E2"]["budgets"]):
                            builder.add(
                                "E2",
                                e2e_config(
                                    dataset,
                                    problem_index,
                                    mode=mode,
                                    approach=approach,
                                    n=n,
                                    seed=seed,
                                    wave_token_capacity=(
                                        int(EXPERIMENTS["E2"]["dvts_siftkv_wave_token_capacity"])
                                        if mode == "siftkv" and approach == "dvts"
                                        else int(COMMON["wave_token_capacity"])
                                    ),
                                ),
                                purpose="four-search semantic and performance comparison",
                            )


def add_e3(builder: TaskBuilder) -> None:
    for dataset in EXPERIMENTS["E3"]["datasets"]:
        for problem_index in problem_indices(dataset):
            for seed in SEEDS:
                for generator, verifier, model_regime in MODEL_PAIRS:
                    for mode in EXPERIMENTS["E3"]["methods"]:
                        for n in E3_N_VALUES:
                            builder.add(
                                "E3",
                                e2e_config(
                                    dataset,
                                    problem_index,
                                    mode=mode,
                                    n=n,
                                    seed=seed,
                                    generator=generator,
                                    verifier=verifier,
                                    model_regime=model_regime,
                                ),
                                purpose="three-model-pair FastTTS/SiftKV Amdahl matrix",
                            )


def add_e4(builder: TaskBuilder) -> None:
    config = EXPERIMENTS["E4"]
    builder.add(
        "E4",
        {
            "kind": "accuracy",
            "source_group": str(config["source_group"]),
            "source_purpose": str(config["source_purpose"]),
            "modes": list(E1_METHODS),
            "selection_rule": "highest_predeclared_prm_aggregate_stable_candidate_index",
            "pass_k": list(config["pass_k"]),
        },
        purpose="derive five-method full-AIME Top-1 and Pass@k without regeneration",
    )


def add_e5(builder: TaskBuilder) -> None:
    config = EXPERIMENTS["E5"]
    for dataset in config["datasets"]:
        for problem_index in problem_indices(dataset):
            for seed in SEEDS:
                for mode in config["methods"]:
                    for iterations in map(int, config["iterations"]):
                        builder.add(
                            "E5",
                            e2e_config(
                                dataset,
                                problem_index,
                                mode=mode,
                                n=int(config["budget"]),
                                seed=seed,
                                iterations=iterations,
                            ),
                            purpose="iteration-depth OFAT scan",
                        )
                    for beam_width in map(int, config["beam_widths"]):
                        builder.add(
                            "E5",
                            e2e_config(
                                dataset,
                                problem_index,
                                mode=mode,
                                n=int(config["budget"]),
                                seed=seed,
                                beam_width=beam_width,
                            ),
                            purpose="beam-width OFAT scan",
                        )


def add_e6(builder: TaskBuilder) -> None:
    config = EXPERIMENTS["E6"]
    for dataset in config["datasets"]:
        for problem_index in problem_indices(dataset):
            for seed in SEEDS:
                for mode in ABLATIONS:
                    for n in E6_N_VALUES:
                        builder.add(
                            "E6",
                            e2e_config(
                                dataset,
                                problem_index,
                                mode=mode,
                                n=n,
                                seed=seed,
                                wave_token_capacity=int(config["wave_token_capacity"]),
                                generator_memory=float(config["generator_memory"]),
                            ),
                            purpose="four-mechanism ablation matrix",
                        )


def add_e7(builder: TaskBuilder) -> None:
    config = EXPERIMENTS["E7"]
    exhaustion_workspace = int(config["resource_exhaustion_workspace_mb"])
    for dataset in config["datasets"]:
        for problem_index in problem_indices(dataset):
            for seed in SEEDS:
                for n in map(int, config["budgets"]):
                    builder.add(
                        "E7",
                        e2e_config(dataset, problem_index, mode="baseline", n=n, seed=seed),
                        purpose="resource-scan FastTTS denominator",
                    )
                    for arena_pages in map(int, config["arena_pages"]):
                        builder.add(
                            "E7",
                            e2e_config(
                                dataset, problem_index, mode="siftkv", n=n, seed=seed,
                                arena_pages=arena_pages,
                            ),
                            purpose="arena-pages OFAT scan",
                        )
                    for wave_capacity in map(int, config["wave_token_capacities"]):
                        builder.add(
                            "E7",
                            e2e_config(
                                dataset, problem_index, mode="siftkv", n=n, seed=seed,
                                wave_token_capacity=wave_capacity,
                            ),
                            purpose="wave-capacity OFAT scan",
                        )
                    for workspace_mb in map(int, config["workspace_mb"]):
                        builder.add(
                            "E7",
                            e2e_config(
                                dataset, problem_index, mode="siftkv", n=n, seed=seed,
                                workspace_mb=workspace_mb,
                            ),
                            purpose="workspace OFAT scan",
                            allowed_outcomes=(
                                ("success", "resource_exhausted")
                                if workspace_mb == exhaustion_workspace
                                else ("success",)
                            ),
                        )


def add_e8(builder: TaskBuilder) -> None:
    config = EXPERIMENTS["E8"]
    for shard_index, cell_indices in enumerate(E8_CELL_SHARDS):
        builder.add(
            "E8",
            {
                "kind": "microbenchmark",
                "model": VERIFIER,
                "design": "ofat",
                "histories": list(map(int, config["histories"])),
                "suffixes": list(map(int, config["suffixes"])),
                "candidates": list(map(int, config["candidates"])),
                "survivor_ratios": list(map(str, config["survivor_ratios"])),
                "arena_pages": int(config["arena_pages"]),
                "workspace_mb": int(config["workspace_mb"]),
                "wave_token_capacity": int(config["wave_token_capacity"]),
                "lmcache_capacity_gb": float(COMMON["lmcache_capacity_gb"]),
                "max_batch_tokens": int(config["max_batch_tokens"]),
                "warmups": int(config["warmups"]),
                "repeats": int(config["repeats"]),
                "bootstrap_samples": int(config["bootstrap_samples"]),
                "seed": int(config["seed"]),
                "cell_indices": list(cell_indices),
            },
            purpose=(
                "19-point OFAT microbenchmark and boundary corners "
                f"(shard {shard_index + 1}/{len(E8_CELL_SHARDS)})"
            ),
        )
    topology = config["topology"]
    builder.add(
        "E8",
        {
            "kind": "topology_microbenchmark",
            "model": VERIFIER,
            "history": int(topology["history"]),
            "suffix": int(topology["suffix"]),
            "siblings": int(topology["siblings"]),
            "survivors": int(topology["survivors"]),
            "round_two_survivors": int(topology["round_two_survivors"]),
            "arena_pages": int(topology["arena_pages"]),
            "workspace_mb": int(topology["workspace_mb"]),
            "seed": int(topology["seed"]),
            "topology": "unique_parent_per_candidate",
        },
        purpose="controlled no-shared-parent candidate topology",
    )


def generate_manifest() -> dict:
    for name in DATASETS:
        load_dataset_rows(name)
    builder = TaskBuilder({})
    add_e1(builder)
    add_e2(builder)
    add_e3(builder)
    add_e4(builder)
    add_e5(builder)
    add_e6(builder)
    add_e7(builder)
    add_e8(builder)
    tasks = sorted(builder.tasks.values(), key=lambda task: task["task_id"])
    manifest = {
        "schema_version": 1,
        "specification": {
            "path": SPEC_PATH.relative_to(PROJECT_ROOT).as_posix(),
            "sha256": sha256_file(SPEC_PATH),
        },
        "scope": "formal",
        "groups": GROUPS,
        "gpu_policy": "runtime_selected_homogeneous_gpu",
        "source_snapshot": source_snapshot(),
        "datasets": {
            name: {
                "path": path.as_posix(),
                "expected_rows": expected,
                "sha256": sha256_file(repository_path(path)),
            }
            for name, (path, expected) in DATASETS.items()
        },
        "task_count": len(tasks),
        "tasks": tasks,
    }
    manifest["manifest_hash"] = stable_config_hash(manifest)
    return manifest


def verify_manifest(manifest: dict) -> None:
    claimed = manifest.get("manifest_hash")
    unsigned = {
        key: value for key, value in manifest.items() if key != "manifest_hash"
    }
    actual = stable_config_hash(unsigned)
    if claimed != actual:
        raise ValueError(f"manifest hash mismatch: {claimed} != {actual}")
    if manifest.get("task_count") != len(manifest.get("tasks", [])):
        raise ValueError("manifest task_count does not match tasks")
    if set(manifest.get("groups", {})) != set(GROUPS):
        raise ValueError("manifest must cover exactly E1-E8")
    task_ids = [task["task_id"] for task in manifest["tasks"]]
    if len(task_ids) != len(set(task_ids)):
        raise ValueError("manifest contains duplicate task IDs")
    exhaustion_workspace = int(
        EXPERIMENTS["E7"]["resource_exhaustion_workspace_mb"]
    )
    for task in manifest["tasks"]:
        outcomes = set(task.get("allowed_outcomes", []))
        if not outcomes or not outcomes <= {"success", "resource_exhausted"}:
            raise ValueError("manifest task has invalid allowed outcomes")
        if "resource_exhausted" in outcomes and not (
            task["groups"] == ["E7"]
            and task["purposes"] == ["workspace OFAT scan"]
            and task["config"].get("workspace_mb") == exhaustion_workspace
        ):
            raise ValueError(
                "resource exhaustion may only be declared for the E7 "
                "minimum-workspace scan"
            )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    manifest = generate_manifest()
    verify_manifest(manifest)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(manifest, indent=2) + "\n")
    counts = {
        group: sum(group in task["groups"] for task in manifest["tasks"])
        for group in GROUPS
    }
    print(json.dumps({
        "task_count": manifest["task_count"],
        "group_task_counts": counts,
        "manifest_hash": manifest["manifest_hash"],
    }, sort_keys=True))


if __name__ == "__main__":
    main()
