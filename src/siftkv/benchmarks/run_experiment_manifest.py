#!/usr/bin/env python
"""Run an immutable experiment manifest on explicitly selected physical GPUs."""

from __future__ import annotations

import argparse
import json
import math
import os
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any

from siftkv.benchmarks.benchmark_metadata import sanitize_metadata, stable_config_hash
from siftkv.benchmarks.experiment_manifest import source_snapshot, verify_manifest


GPU_KINDS = {"e2e", "microbenchmark", "topology_microbenchmark"}
RESOURCE_EXHAUSTION_PATTERNS = (
    "torch.OutOfMemoryError",
    "CUDA out of memory",
    "Failed to allocate memory",
    "selection frontier exhausted",
    "SiftKV physical suffix arena requires",
    "No available memory for the cache blocks",
)
SIFTKV_RUNTIME_MODES = {
    "siftkv",
    "lmcache",
    "no_continuation_ledger",
    "store_all",
    "recompute_winners",
    "no_ancestry_coalescing",
}
REQUIRED_SIFTKV_TELEMETRY = {
    "candidates_scored",
    "candidates_selected",
    "full_tokens_requested",
    "historical_tokens_reused",
    "pending_cuda_intervals",
}


def pairing_hash(task: dict) -> str:
    config = task["config"]
    if config["kind"] != "e2e":
        return task["task_hash"]
    pairing_config = {
        key: config[key]
        for key in (
            "dataset",
            "problem_id",
            "approach",
            "n",
            "beam_width",
            "iterations",
            "max_tokens",
            "temperature",
            "top_p",
            "stop",
            "agg_strategy",
            "batch_size",
            "lookahead",
            "seed",
            "generator",
            "verifier",
            "generator_memory",
            "verifier_memory",
            "exact_first_materialization",
        )
    }
    return stable_config_hash(pairing_config)


def ab_order_hash(task: dict) -> str:
    """Return the protocol-defined hash used only to balance AB/BA order."""
    config = task["config"]
    if config["kind"] != "e2e":
        return task["task_hash"]
    return stable_config_hash({
        key: config[key]
        for key in ("dataset", "problem_id", "n", "seed")
    })


def paired_task_sort_key(task: dict) -> tuple[str, int, str]:
    digest = pairing_hash(task).split(":", 1)[1]
    order_digest = ab_order_hash(task).split(":", 1)[1]
    baseline_first = int(order_digest[-1], 16) % 2 == 0
    mode = task["config"].get("mode")
    if mode == ("baseline" if baseline_first else "siftkv"):
        method_order = 0
    elif mode == ("siftkv" if baseline_first else "baseline"):
        method_order = 1
    else:
        method_order = 2
    return digest, method_order, task["task_id"]


def atomic_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2) + "\n")
    temporary.replace(path)


def _require_finite_numbers(value: Any, path: str) -> None:
    if isinstance(value, bool) or value is None or isinstance(value, str):
        return
    if isinstance(value, (int, float)):
        if not math.isfinite(value):
            raise ValueError(f"{path} contains a non-finite number")
        return
    if isinstance(value, list):
        for index, item in enumerate(value):
            _require_finite_numbers(item, f"{path}[{index}]")
        return
    if isinstance(value, dict):
        for key, item in value.items():
            _require_finite_numbers(item, f"{path}.{key}")


def _one_problem_positive_values(
    results: dict,
    key: str,
    *,
    allow_zero: bool = False,
) -> list[float]:
    value = results.get(key)
    if not isinstance(value, list) or len(value) != 1 or not isinstance(value[0], list):
        raise ValueError(f"E2E {key} must contain exactly one problem-level list")
    values = value[0]
    minimum_invalid = (lambda item: item < 0) if allow_zero else (lambda item: item <= 0)
    if not values or any(
        not isinstance(item, (int, float))
        or isinstance(item, bool)
        or not math.isfinite(item)
        or minimum_invalid(item)
        for item in values
    ) or (allow_zero and not any(item > 0 for item in values)):
        requirement = "finite non-negative values with at least one positive value" if allow_zero else "finite positive values"
        raise ValueError(f"E2E {key} must contain {requirement}")
    return [float(item) for item in values]


def _validate_e2e_results(config: dict, run: dict) -> None:
    search_wall_s = run.get("search_wall_s")
    if (
        not isinstance(search_wall_s, (int, float))
        or isinstance(search_wall_s, bool)
        or not math.isfinite(search_wall_s)
        or search_wall_s <= 0
    ):
        raise ValueError("E2E search wall time must be finite and positive")
    results = run.get("results")
    if not isinstance(results, dict):
        raise ValueError("E2E measured run is missing results")
    _require_finite_numbers(results, "E2E results")
    effective_tokens = _one_problem_positive_values(
        results, "effective_num_tokens", allow_zero=True
    )
    completion_times = _one_problem_positive_values(results, "completion_time")
    if len(effective_tokens) != len(completion_times):
        raise ValueError("E2E effective-token and completion-time counts differ")
    for key in ("total_generator_latency_s", "total_verifier_latency_s"):
        value = results.get(key)
        if (
            not isinstance(value, (int, float))
            or isinstance(value, bool)
            or not math.isfinite(value)
            or value <= 0
        ):
            raise ValueError(f"E2E {key} must be finite and positive")
    for key in ("n_generator_latency_s", "n_verifier_latency_s"):
        value = results.get(key)
        if (
            not isinstance(value, (int, float))
            or isinstance(value, bool)
            or not math.isfinite(value)
            or value < 0
        ):
            raise ValueError(f"E2E {key} must be finite and non-negative")
    total_num_tokens = results.get("total_num_tokens")
    if (
        not isinstance(total_num_tokens, int)
        or isinstance(total_num_tokens, bool)
        or total_num_tokens <= 0
    ):
        raise ValueError("E2E total_num_tokens must be a positive integer")
    n_completion_tokens = results.get("n_completion_tokens")
    if (
        not isinstance(n_completion_tokens, int)
        or isinstance(n_completion_tokens, bool)
        or not 0 <= n_completion_tokens <= total_num_tokens
    ):
        raise ValueError(
            "E2E n_completion_tokens must be between zero and total_num_tokens"
        )
    traces = results.get("round_traces")
    if not isinstance(traces, list) or not traces:
        raise ValueError("E2E result is missing round traces")
    if any(
        not isinstance(trace, dict)
        or not isinstance(trace.get("candidates"), list)
        or not trace["candidates"]
        for trace in traces
    ):
        raise ValueError("E2E round trace contains no candidates")
    if config["mode"] in SIFTKV_RUNTIME_MODES:
        telemetry = results.get("siftkv_metrics")
        if not isinstance(telemetry, dict) or not telemetry:
            raise ValueError("SiftKV E2E result is missing runtime telemetry")
        missing = REQUIRED_SIFTKV_TELEMETRY - set(telemetry)
        if missing:
            raise ValueError(f"SiftKV telemetry is missing fields: {sorted(missing)}")
        if results.get("verifier_runtime_metrics") != telemetry:
            raise ValueError("SiftKV telemetry copies disagree")
        if telemetry["pending_cuda_intervals"] != 0:
            raise ValueError("SiftKV telemetry contains unsynchronized CUDA intervals")
        if any(
            not isinstance(value, (int, float))
            or isinstance(value, bool)
            or value < 0
            for value in telemetry.values()
        ):
            raise ValueError("SiftKV telemetry contains invalid values")


def task_command(task: dict, output: Path) -> list[str]:
    config = task["config"]
    if config["kind"] == "e2e":
        command = [
            sys.executable,
            "-m",
            "siftkv.benchmarks.e2e_benchmark",
            "--mode", config["mode"],
            "--approach", config["approach"],
            "--n", str(config["n"]),
            "--beam-width", str(config["beam_width"]),
            "--iterations", str(config["iterations"]),
            "--max-tokens", str(config["max_tokens"]),
            "--temperature", str(config["temperature"]),
            "--top-p", str(config["top_p"]),
            "--agg-strategy", config["agg_strategy"],
            "--lookahead", str(config["lookahead"]),
            "--generator", config["generator"],
            "--verifier", config["verifier"],
            "--dataset-path", config["dataset_path"],
            "--problem-index", str(config["problem_index"]),
            "--seed", str(config["seed"]),
            "--repeats", "1",
            "--warmups", "1",
            "--generator-memory", str(config["generator_memory"]),
            "--verifier-memory", str(config["verifier_memory"]),
            "--arena-pages", str(config["arena_pages"]),
            "--wave-token-capacity", str(config["wave_token_capacity"]),
            "--workspace-mb", str(config["workspace_mb"]),
            "--lmcache-capacity-gb", str(config["lmcache_capacity_gb"]),
            "--continuation-payload-budget-gb",
            str(config["continuation_payload_budget_gb"]),
            "--exact-refiner", config["exact_refiner"],
            "--exact-first-materialization", config["exact_first_materialization"],
            "--output", str(output),
        ]
        if config["stop"] is None:
            command.append("--no-stop")
        else:
            command.extend(["--stop", config["stop"]])
        if config["full_fasttts"]:
            command.append("--full-fasttts")
        if config["formal"]:
            command.append("--formal")
        return command
    if config["kind"] == "microbenchmark":
        command = [
            sys.executable,
            "-m",
            "siftkv.benchmarks.siftkv_microbenchmark",
            "--model", config["model"],
            "--design", config["design"],
            "--histories", *map(str, config["histories"]),
            "--suffixes", *map(str, config["suffixes"]),
            "--candidates", *map(str, config["candidates"]),
            "--survivor-ratios", *config["survivor_ratios"],
            "--arena-pages", str(config["arena_pages"]),
            "--workspace-mb", str(config["workspace_mb"]),
            "--wave-token-capacity", str(config["wave_token_capacity"]),
            "--lmcache-capacity-gb", str(config["lmcache_capacity_gb"]),
            "--max-batch-tokens", str(config["max_batch_tokens"]),
            "--warmups", str(config["warmups"]),
            "--repeats", str(config["repeats"]),
            "--bootstrap-samples", str(config["bootstrap_samples"]),
            "--seed", str(config["seed"]),
            "--output", str(output),
        ]
        if config.get("cell_indices") is not None:
            command.extend([
                "--cell-indices", *map(str, config["cell_indices"])
            ])
        return command
    if config["kind"] == "topology_microbenchmark":
        return [
            sys.executable,
            "-m",
            "siftkv.benchmarks.siftkv_topology_microbenchmark",
            "--model", config["model"],
            "--history", str(config["history"]),
            "--suffix", str(config["suffix"]),
            "--siblings", str(config["siblings"]),
            "--survivors", str(config["survivors"]),
            "--round-two-survivors", str(config["round_two_survivors"]),
            "--arena-pages", str(config["arena_pages"]),
            "--workspace-mb", str(config["workspace_mb"]),
            "--seed", str(config["seed"]),
            "--unique-parent-control",
            "--output", str(output),
        ]
    raise ValueError(f"task kind has no direct GPU command: {config['kind']}")


def validate_task_output(task: dict, output: Path, physical_gpu: int | None) -> dict:
    if not output.is_file():
        raise ValueError("task did not create its output artifact")
    payload = json.loads(output.read_text())
    config = task["config"]
    if config["kind"] == "e2e":
        artifact_schema = payload.get("schema_version", 0)
        if artifact_schema != 8:
            raise ValueError("E2E artifact uses a stale schema")
        expected = {
            "mode": config["mode"],
            "approach": config["approach"],
            "n": config["n"],
            "beam_width": config["beam_width"],
            "iterations": config["iterations"],
            "max_tokens": config["max_tokens"],
            "temperature": config["temperature"],
            "top_p": config["top_p"],
            "stop": config["stop"],
            "batch_size": 1,
            "agg_strategy": config["agg_strategy"],
            "lookahead": config["lookahead"],
            "seed": config["seed"],
            "generator": config["generator"],
            "verifier": config["verifier"],
            "generator_memory": config["generator_memory"],
            "verifier_memory": config["verifier_memory"],
            "full_fasttts": config["full_fasttts"],
            "formal_run": config["formal"],
            "arena_pages": config["arena_pages"],
            "wave_token_capacity": config["wave_token_capacity"],
            "workspace_mb": config["workspace_mb"],
            "lmcache_capacity_gb": config["lmcache_capacity_gb"],
            "continuation_payload_budget_gb": config[
                "continuation_payload_budget_gb"
            ],
            "exact_refiner": config["exact_refiner"],
            "exact_first_materialization": config["exact_first_materialization"],
            "physical_gpu": physical_gpu,
            "source_snapshot_hash": task.get("source_snapshot_hash"),
        }
        mismatches = {
            key: (payload.get(key), value)
            for key, value in expected.items()
            if payload.get(key) != value
        }
        if mismatches:
            raise ValueError(f"E2E artifact config mismatch: {mismatches}")
        if payload.get("formal_contract") != (
            "vllm_tts" if config["mode"] == "vllm_tts" else "fasttts"
        ):
            raise ValueError("E2E formal contract mismatch")
        if payload.get("vllm_attention_backend") != "FLASHINFER":
            raise ValueError("E2E artifact did not use FlashInfer")
        if not isinstance(payload.get("software_versions"), dict):
            raise ValueError("E2E software versions are missing")
        if not isinstance(payload.get("question"), str) or not payload["question"]:
            raise ValueError("E2E artifact is missing the question")
        if str(payload.get("problem", {}).get("id")) != config["problem_id"]:
            raise ValueError("E2E artifact problem ID mismatch")
        if payload.get("problem", {}).get("answer") is None:
            raise ValueError("E2E artifact is missing the reference answer")
        comparison_config = payload.get("comparison_config")
        run_config = payload.get("run_config")
        if not isinstance(comparison_config, dict) or not isinstance(run_config, dict):
            raise ValueError("E2E artifact is missing immutable configs")
        if payload.get("comparison_config_hash") != stable_config_hash(comparison_config):
            raise ValueError("E2E comparison config hash mismatch")
        if payload.get("config_hash") != stable_config_hash(run_config):
            raise ValueError("E2E run config hash mismatch")
        expected_run_config = {
            **comparison_config,
            "mode": config["mode"],
            "arena_pages": config["arena_pages"],
            "wave_token_capacity": config["wave_token_capacity"],
            "workspace_mb": config["workspace_mb"],
            "lmcache_capacity_gb": config["lmcache_capacity_gb"],
            "continuation_payload_budget_gb": config[
                "continuation_payload_budget_gb"
            ],
            "fixed_linear_rows": payload.get("fixed_linear_rows"),
            "exact_refiner": config["exact_refiner"],
            "exact_first_materialization": config["exact_first_materialization"],
        }
        if run_config != expected_run_config:
            raise ValueError("E2E embedded run config is inconsistent")
        comparison_expected = {
            "approach": config["approach"],
            "problem": payload.get("problem"),
            "question": payload.get("question"),
            "generator": config["generator"],
            "verifier": config["verifier"],
            "n": config["n"],
            "beam_width": config["beam_width"],
            "iterations": config["iterations"],
            "max_tokens": config["max_tokens"],
            "temperature": config["temperature"],
            "top_p": config["top_p"],
            "stop": config["stop"],
            "lookahead": config["lookahead"],
            "batch_size": 1,
            "agg_strategy": config["agg_strategy"],
            "seed": config["seed"],
            "full_fasttts": config["full_fasttts"],
            "generator_memory": config["generator_memory"],
            "verifier_memory": config["verifier_memory"],
            "formal_run": config["formal"],
            "vllm_attention_backend": "FLASHINFER",
        }
        if comparison_config != comparison_expected:
            raise ValueError("E2E embedded comparison config is inconsistent")
        revisions = payload.get("model_revisions")
        if not isinstance(revisions, dict) or set(revisions) != {"generator", "verifier"}:
            raise ValueError("E2E artifact is missing model revisions")
        if any(
            not isinstance(revision, dict) or not revision.get("config_sha256")
            for revision in revisions.values()
        ):
            raise ValueError("E2E artifact has incomplete model revisions")
        expected_source = task.get("source_snapshot_hash")
        if expected_source and payload.get("source_snapshot_hash") != expected_source:
            raise ValueError("E2E artifact source snapshot mismatch")
        if len(payload.get("runs", [])) != 1:
            raise ValueError("manifest leaf must contain exactly one measured run")
        initialization_s = payload.get("initialization_s")
        if (
            not isinstance(initialization_s, (int, float))
            or isinstance(initialization_s, bool)
            or not math.isfinite(initialization_s)
            or initialization_s <= 0
        ):
            raise ValueError("E2E initialization time is invalid")
        pre_leaf_reset = payload.get("pre_leaf_task_state_reset")
        if (
            not isinstance(pre_leaf_reset, dict)
            or set(pre_leaf_reset) != {"generator", "verifier"}
            or not all(pre_leaf_reset.values())
        ):
            raise ValueError("E2E artifact lacks a successful leaf-state reset")
        warmups = payload.get("warmup_runs")
        if (
            not isinstance(warmups, list)
            or len(warmups) != 1
            or warmups[0].get("warmup") != 0
            or not isinstance(warmups[0].get("wall_s"), (int, float))
            or not math.isfinite(warmups[0]["wall_s"])
            or warmups[0]["wall_s"] <= 0
        ):
            raise ValueError("E2E artifact lacks one valid warmup")
        post_warmup_reset = payload.get("post_warmup_prefix_cache_reset")
        if (
            not isinstance(post_warmup_reset, dict)
            or not post_warmup_reset
            or not all(post_warmup_reset.values())
        ):
            raise ValueError("E2E post-warmup cache reset was not successful")
        run = payload["runs"][0]
        reset = run.get("pre_run_prefix_cache_reset")
        if reset is None:
            raise ValueError("E2E artifact does not prove pre-run cache reset")
        if not isinstance(reset, dict) or not reset or not all(reset.values()):
            raise ValueError("E2E pre-run cache reset was not successful")
        _validate_e2e_results(config, run)
        resource_usage = run.get("resource_usage", {})
        if (
            resource_usage.get("sample_count", 0) <= 0
            or resource_usage.get("peak_process_tree_rss_bytes", 0) <= 0
            or resource_usage.get("peak_gpu_memory_used_bytes", 0) <= 0
            or resource_usage.get("sampling_errors")
        ):
            raise ValueError("E2E artifact lacks valid peak resource samples")
    elif config["kind"] == "microbenchmark":
        if payload.get("schema_version", 0) < 9:
            raise ValueError("microbenchmark artifact uses a stale schema")
        expected_config = {
            "model": config["model"],
            "design": config["design"],
            "histories": config["histories"],
            "suffixes": config["suffixes"],
            "candidate_counts": config["candidates"],
            "survivor_ratios": config["survivor_ratios"],
            "arena_pages": config["arena_pages"],
            "workspace_mb": config["workspace_mb"],
            "wave_token_capacity": config["wave_token_capacity"],
            "lmcache_capacity_gb": config["lmcache_capacity_gb"],
            "max_batch_tokens": config["max_batch_tokens"],
            "warmups": config["warmups"],
            "repeats": config["repeats"],
            "bootstrap_samples": config["bootstrap_samples"],
            "seed": config["seed"],
            "cell_indices": config.get("cell_indices"),
            "siftkv_measurement_scope": "raw_layer_streamed_kernel_path",
            "siftkv_exact_selection_validation": "paired_vllm_e2e_trace",
        }
        mismatches = {
            key: (payload.get(key), value)
            for key, value in expected_config.items()
            if payload.get(key) != value
        }
        if mismatches:
            raise ValueError(f"microbenchmark config mismatch: {mismatches}")
        expected_systems = {
            "full_prefill",
            "native_step_ledger",
            "lmcache_layerwise",
            "siftkv_layer_streamed",
        }
        if set(payload.get("systems", [])) != expected_systems:
            raise ValueError("microbenchmark does not cover every declared system")
        if payload.get("cuda_visible_devices") != str(physical_gpu):
            raise ValueError("microbenchmark physical GPU mismatch")
        if not isinstance(payload.get("software_versions"), dict):
            raise ValueError("microbenchmark software versions are missing")
        revision = payload.get("model_revision")
        if not isinstance(revision, dict) or not revision.get("config_sha256"):
            raise ValueError("microbenchmark model revision is missing")
        expected_source = task.get("source_snapshot_hash")
        if expected_source and payload.get("source_snapshot_hash") != expected_source:
            raise ValueError("microbenchmark source snapshot mismatch")
        from siftkv.benchmarks.siftkv_microbenchmark import build_experiment_cells
        from fractions import Fraction

        def cell_key(cell: dict) -> tuple[int, int, int, str]:
            return (
                cell["history_tokens"],
                cell["suffix_tokens"],
                cell["candidate_count"],
                cell["survivor_ratio"],
            )

        all_cells = build_experiment_cells(
            config["histories"],
            config["suffixes"],
            config["candidates"],
            [Fraction(value) for value in config["survivor_ratios"]],
            design=config["design"],
        )
        cell_indices = config.get("cell_indices")
        if cell_indices is None:
            cell_indices = list(range(len(all_cells)))
        if (
            not cell_indices
            or len(cell_indices) != len(set(cell_indices))
            or any(index < 0 or index >= len(all_cells) for index in cell_indices)
        ):
            raise ValueError("microbenchmark task has invalid cell indices")
        expected_cells = {
            (history, suffix, candidates, str(ratio))
            for history, suffix, candidates, ratio in (
                all_cells[index] for index in cell_indices
            )
        }
        if payload.get("total_cell_count") != len(all_cells):
            raise ValueError("microbenchmark total cell count is invalid")
        declared_cells = [cell_key(cell) for cell in payload.get("cells", [])]
        records = payload.get("records", [])
        record_cells = [cell_key(record) for record in records]
        if (
            len(declared_cells) != len(set(declared_cells))
            or set(declared_cells) != expected_cells
        ):
            raise ValueError("microbenchmark declared cell coverage is invalid")
        if len(records) != len(expected_cells) or set(record_cells) != expected_cells:
            raise ValueError("microbenchmark did not produce every declared cell")
        if len(record_cells) != len(set(record_cells)):
            raise ValueError("microbenchmark contains duplicate records")
        correctness_fields = (
            ("reward_max_abs_error", "reward_mean_abs_error", "topk_overlap"),
            (
                "raw_layer_streamed_reward_max_abs_error",
                "raw_layer_streamed_reward_mean_abs_error",
                "raw_layer_streamed_topk_overlap",
            ),
            (
                "lmcache_reward_max_abs_error",
                "lmcache_reward_mean_abs_error",
                "lmcache_topk_overlap",
            ),
        )
        for record in records:
            if record.get("correctness_reference") != "sequential_full_prefill_batch1":
                raise ValueError("microbenchmark correctness reference mismatch")
            for timing_key in ("timing_samples_ms", "cuda_timing_samples_ms"):
                timings = record.get(timing_key, {})
                if set(timings) != expected_systems:
                    raise ValueError("microbenchmark timing coverage is incomplete")
                if any(
                    len(samples) != config["repeats"]
                    or any(not math.isfinite(value) or value < 0 for value in samples)
                    for samples in timings.values()
                ):
                    raise ValueError("microbenchmark timing samples are invalid")
            for maximum, mean, overlap in correctness_fields:
                values = (record.get(maximum), record.get(mean), record.get(overlap))
                if any(
                    not isinstance(value, (int, float)) or not math.isfinite(value)
                    for value in values
                ):
                    raise ValueError("microbenchmark correctness fields are invalid")
                if values[0] < 0 or values[1] < 0 or not 0 <= values[2] <= 1:
                    raise ValueError("microbenchmark correctness values are invalid")
            reduction = record.get("token_work_reduction")
            if (
                not isinstance(reduction, (int, float))
                or not math.isfinite(reduction)
                or reduction <= 0
            ):
                raise ValueError("microbenchmark token-work reduction is invalid")
    elif config["kind"] == "accuracy":
        records = payload.get("records")
        if payload.get("schema_version") != 1 or not isinstance(records, list) or not records:
            raise ValueError("accuracy artifact is empty or invalid")
        if payload.get("selection_rule") != config["selection_rule"]:
            raise ValueError("accuracy selection rule mismatch")
        if payload.get("declared_pass_k") != config["pass_k"]:
            raise ValueError("accuracy Pass@k declaration mismatch")
        expected_source = task.get("source_snapshot_hash")
        if expected_source and payload.get("source_snapshot_hash") != expected_source:
            raise ValueError("accuracy artifact source snapshot mismatch")
        for record in records:
            candidate_count = record.get("candidate_count")
            n = record.get("n")
            ranking = record.get("ranking")
            if (
                record.get("mode") not in config["modes"]
                or not isinstance(n, int)
                or n <= 0
                or not isinstance(candidate_count, int)
                or candidate_count <= 0
                or not isinstance(ranking, list)
                or sorted(ranking) != list(range(candidate_count))
            ):
                raise ValueError("accuracy record configuration or ranking is invalid")
            top1 = record.get("top1_candidate_index")
            if top1 != ranking[0] or not isinstance(record.get("top1_correct"), bool):
                raise ValueError("accuracy Top-1 result is invalid")
            expected_ks = {
                str(value)
                for value in (1, 4, 16, 32, 64, n)
                if value <= n and value <= candidate_count
            }
            pass_at_k = record.get("pass_at_k")
            if (
                not isinstance(pass_at_k, dict)
                or set(pass_at_k) != expected_ks
                or not all(isinstance(value, bool) for value in pass_at_k.values())
            ):
                raise ValueError("accuracy Pass@k result is invalid")
            for hash_key in ("config_hash", "comparison_config_hash"):
                value = record.get(hash_key)
                if not isinstance(value, str) or not value.startswith("sha256:"):
                    raise ValueError("accuracy record lacks source config hashes")
    elif config["kind"] == "topology_microbenchmark":
        if payload.get("schema_version", 0) < 5:
            raise ValueError("topology microbenchmark artifact uses a stale schema")
        expected = {
            "model": config["model"],
            "history": config["history"],
            "suffix": config["suffix"],
            "siblings": config["siblings"],
            "survivors": config["survivors"],
            "arena_pages": config["arena_pages"],
            "workspace_mb": config["workspace_mb"],
            "seed": config["seed"],
            "topology": config["topology"],
            "unique_parent_control": True,
            "round_two_parent_count": config["siblings"],
            "round_two_candidate_count": config["siblings"],
            "round_two_survivors": config["round_two_survivors"],
            "round_two_all_parents_unique": True,
            "cuda_visible_devices": str(physical_gpu),
            "source_snapshot_hash": task.get("source_snapshot_hash"),
        }
        mismatches = {
            key: (payload.get(key), value)
            for key, value in expected.items()
            if payload.get(key) != value
        }
        if mismatches:
            raise ValueError(f"topology microbenchmark mismatch: {mismatches}")
        if not isinstance(payload.get("software_versions"), dict):
            raise ValueError("topology microbenchmark software versions are missing")
        revision = payload.get("model_revision")
        if not isinstance(revision, dict) or not revision.get("config_sha256"):
            raise ValueError("topology microbenchmark model revision is missing")
        records = payload.get("records", [])
        if len(records) != 2 or not all(
            record.get("selection_set_agreement") for record in records
        ):
            raise ValueError("topology microbenchmark selection mismatch")
        for record in records:
            error = record.get("reward_max_abs_error")
            overlap = record.get("topk_overlap")
            if (
                not isinstance(error, (int, float))
                or not math.isfinite(error)
                or error < 0
                or not isinstance(overlap, (int, float))
                or not math.isfinite(overlap)
                or not 0 <= overlap <= 1
            ):
                raise ValueError("topology microbenchmark diagnostics are invalid")
    else:
        raise ValueError(f"unknown task kind: {config['kind']}")
    return payload


def validate_resource_outcome(
    task: dict, output: Path, physical_gpu: int | None
) -> dict:
    if "resource_exhausted" not in task.get("allowed_outcomes", []):
        raise ValueError("task does not allow resource exhaustion")
    payload = json.loads(output.read_text())
    expected = {
        "schema_version": 1,
        "outcome": "resource_exhausted",
        "task_id": task["task_id"],
        "task_hash": task["task_hash"],
        "physical_gpu": physical_gpu,
        "source_snapshot_hash": task.get("source_snapshot_hash"),
    }
    mismatches = {
        key: (payload.get(key), value)
        for key, value in expected.items()
        if payload.get(key) != value
    }
    if mismatches:
        raise ValueError(f"resource outcome mismatch: {mismatches}")
    if payload.get("matched_pattern") not in RESOURCE_EXHAUSTION_PATTERNS:
        raise ValueError("resource outcome lacks a recognized exhaustion signature")
    if not isinstance(payload.get("attempts"), int) or payload["attempts"] <= 0:
        raise ValueError("resource outcome has invalid attempt count")
    return payload


def classify_resource_exhaustion(log_path: Path) -> str | None:
    try:
        text = log_path.read_text(errors="replace")
    except OSError:
        return None
    return next(
        (pattern for pattern in RESOURCE_EXHAUSTION_PATTERNS if pattern in text),
        None,
    )


def gpu_memory_used_mb(physical_gpu: int) -> int:
    result = subprocess.run(
        [
            "nvidia-smi",
            f"--id={physical_gpu}",
            "--query-gpu=memory.used",
            "--format=csv,noheader,nounits",
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    return int(result.stdout.strip())


def wait_for_gpu_idle(
    physical_gpu: int,
    *,
    threshold_mb: int = 1024,
    timeout_s: float = 120.0,
    poll_s: float = 2.0,
) -> int:
    """Wait for CUDA contexts from the preceding task to release memory."""
    deadline = time.monotonic() + timeout_s
    while True:
        used_mb = gpu_memory_used_mb(physical_gpu)
        if used_mb <= threshold_mb or time.monotonic() >= deadline:
            return used_mb
        time.sleep(poll_s)


def task_environment(
    physical_gpu: int | None,
    source_hash: str,
    runtime_dir: Path,
) -> dict[str, str]:
    env = os.environ.copy()
    executable_dir = str(Path(sys.executable).resolve().parent)
    inherited_path = env.get("PATH", "")
    temp_dir = runtime_dir / "tmp"
    torch_extensions_dir = runtime_dir / "torch_extensions"
    triton_cache_dir = runtime_dir / "triton"
    flashinfer_base_dir = runtime_dir / "flashinfer"
    xdg_cache_dir = runtime_dir / "xdg"
    hf_home_dir = runtime_dir / "hf"
    for path in (
        temp_dir,
        torch_extensions_dir,
        triton_cache_dir,
        flashinfer_base_dir,
        xdg_cache_dir,
        hf_home_dir,
    ):
        path.mkdir(parents=True, exist_ok=True)
    env.update({
        "PATH": executable_dir + (os.pathsep + inherited_path if inherited_path else ""),
        "TMPDIR": str(temp_dir.resolve()),
        "TORCH_EXTENSIONS_DIR": str(torch_extensions_dir.resolve()),
        "TRITON_CACHE_DIR": str(triton_cache_dir.resolve()),
        "FLASHINFER_WORKSPACE_BASE": str(flashinfer_base_dir.resolve()),
        "XDG_CACHE_HOME": str(xdg_cache_dir.resolve()),
        "HF_HOME": str(hf_home_dir.resolve()),
        "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
        "TORCH_CUDA_ARCH_LIST": "8.9",
        "VLLM_NO_USAGE_STATS": "1",
        "SIFTKV_SOURCE_SNAPSHOT_HASH": source_hash,
    })
    if physical_gpu is not None:
        env.update({
            "CUDA_VISIBLE_DEVICES": str(physical_gpu),
            "VLLM_ATTENTION_BACKEND": "FLASHINFER",
        })
    return env


class ManifestRunner:
    def __init__(
        self,
        manifest: dict,
        results_dir: Path,
        *,
        timeout_s: int,
        max_retries: int,
    ) -> None:
        self.manifest = manifest
        self.results_dir = results_dir
        self.timeout_s = timeout_s
        self.max_retries = max_retries
        self.status_path = results_dir / "status.json"
        self.lock = threading.Lock()
        self.stop_event = threading.Event()
        self.active_processes: dict[int, subprocess.Popen] = {}
        if self.status_path.is_file():
            self.status = json.loads(self.status_path.read_text())
            if self.status.get("manifest_hash") != manifest["manifest_hash"]:
                raise ValueError("status belongs to a different manifest")
        else:
            self.status = {
                "schema_version": 1,
                "manifest_hash": manifest["manifest_hash"],
                "tasks": {},
            }

    def artifact_path(self, task: dict) -> Path:
        return self.results_dir / "artifacts" / f"{task['task_id']}.json"

    def log_path(self, task: dict, attempt: int) -> Path:
        return self.results_dir / "logs" / f"{task['task_id']}.attempt{attempt}.log"

    def update_status(self, task_id: str, **values: Any) -> None:
        with self.lock:
            entry = self.status["tasks"].setdefault(task_id, {})
            entry.update(sanitize_metadata(values))
            atomic_json(self.status_path, self.status)

    def already_complete(self, task: dict) -> bool:
        entry = self.status["tasks"].get(task["task_id"], {})
        if entry.get("state") not in {"succeeded", "resource_exhausted"}:
            return False
        try:
            task_with_source = {
                **task,
                "source_snapshot_hash": self.manifest["source_snapshot"]["sha256"],
            }
            validator = (
                validate_task_output
                if entry.get("state") == "succeeded"
                else validate_resource_outcome
            )
            validator(task_with_source, self.artifact_path(task), entry.get("physical_gpu"))
        except Exception:
            return False
        return True

    def run_gpu_task(self, task: dict, physical_gpu: int) -> bool:
        if self.already_complete(task):
            return True
        output = self.artifact_path(task)
        output.parent.mkdir(parents=True, exist_ok=True)
        for attempt in range(1, self.max_retries + 2):
            if self.stop_event.is_set():
                self.update_status(task["task_id"], state="interrupted")
                return False
            current_source = source_snapshot()["sha256"]
            expected_source = self.manifest["source_snapshot"]["sha256"]
            if current_source != expected_source:
                self.update_status(
                    task["task_id"],
                    state="failed",
                    error="source tree changed after manifest generation",
                    attempts=attempt - 1,
                )
                return False
            used_mb = wait_for_gpu_idle(physical_gpu)
            if used_mb > 1024:
                error = f"GPU{physical_gpu} is occupied ({used_mb} MiB used); refusing to interfere"
                self.update_status(
                    task["task_id"], state="failed", error=error, attempts=attempt - 1
                )
                return False
            command = task_command(task, output)
            if task["config"]["kind"] != "microbenchmark":
                output.unlink(missing_ok=True)
            log_path = self.log_path(task, attempt)
            log_path.parent.mkdir(parents=True, exist_ok=True)
            env = task_environment(
                physical_gpu,
                expected_source,
                self.results_dir / "runtime" / f"gpu{physical_gpu}",
            )
            task_with_source = {
                **task,
                "source_snapshot_hash": expected_source,
            }
            started = time.time()
            self.update_status(
                task["task_id"],
                state="running",
                physical_gpu=physical_gpu,
                attempts=attempt,
                command=command,
                started_at=started,
                log=str(log_path),
            )
            try:
                with log_path.open("w") as log:
                    process = subprocess.Popen(
                        command,
                        cwd=Path(__file__).resolve().parents[3],
                        env=env,
                        stdout=log,
                        stderr=subprocess.STDOUT,
                        text=True,
                        start_new_session=True,
                    )
                    with self.lock:
                        self.active_processes[process.pid] = process
                    try:
                        returncode = process.wait(timeout=self.timeout_s)
                    except subprocess.TimeoutExpired:
                        self._terminate_process_group(process)
                        raise
                    finally:
                        with self.lock:
                            self.active_processes.pop(process.pid, None)
                if self.stop_event.is_set():
                    self.update_status(task["task_id"], state="interrupted")
                    return False
                if returncode != 0:
                    raise RuntimeError(f"process exited with code {returncode}")
                payload = validate_task_output(task_with_source, output, physical_gpu)
            except Exception as error:
                matched_pattern = classify_resource_exhaustion(log_path)
                if (
                    attempt > self.max_retries
                    and matched_pattern is not None
                    and "resource_exhausted" in task.get("allowed_outcomes", [])
                ):
                    payload = {
                        "schema_version": 1,
                        "outcome": "resource_exhausted",
                        "task_id": task["task_id"],
                        "task_hash": task["task_hash"],
                        "physical_gpu": physical_gpu,
                        "source_snapshot_hash": expected_source,
                        "attempts": attempt,
                        "matched_pattern": matched_pattern,
                        "exception": f"{type(error).__name__}: {error}",
                        "log": str(log_path),
                    }
                    atomic_json(output, payload)
                    validate_resource_outcome(task_with_source, output, physical_gpu)
                    self.update_status(
                        task["task_id"],
                        state="resource_exhausted",
                        outcome="resource_exhausted",
                        error=None,
                        finished_at=time.time(),
                        duration_s=time.time() - started,
                        artifact=str(output),
                        matched_pattern=matched_pattern,
                    )
                    return True
                self.update_status(
                    task["task_id"],
                    state="retrying" if attempt <= self.max_retries else "failed",
                    error=f"{type(error).__name__}: {error}",
                    finished_at=time.time(),
                )
                continue
            self.update_status(
                task["task_id"],
                state="succeeded",
                error=None,
                finished_at=time.time(),
                duration_s=time.time() - started,
                artifact=str(output),
                artifact_config_hash=payload.get("config_hash"),
            )
            return True
        return False

    def _terminate_process_group(process: subprocess.Popen) -> None:
        if process.poll() is not None:
            return
        try:
            os.killpg(process.pid, signal.SIGTERM)
            process.wait(timeout=30)
        except (ProcessLookupError, subprocess.TimeoutExpired):
            if process.poll() is None:
                try:
                    os.killpg(process.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                process.wait()

    def cancel(self) -> None:
        self.stop_event.set()
        with self.lock:
            processes = list(self.active_processes.values())
        for process in processes:
            self._terminate_process_group(process)

    def run_accuracy_task(self, task: dict) -> bool:
        if self.already_complete(task):
            return True
        expected_source = self.manifest["source_snapshot"]["sha256"]
        if source_snapshot()["sha256"] != expected_source:
            self.update_status(
                task["task_id"],
                state="failed",
                error="source tree changed after manifest generation",
                attempts=0,
            )
            return False
        config = task["config"]
        source_tasks = [
            candidate
            for candidate in self.manifest["tasks"]
            if config["source_purpose"] in candidate["purposes"]
            and candidate["config"].get("mode") in config["modes"]
        ]
        missing = [candidate["task_id"] for candidate in source_tasks if not self.already_complete(candidate)]
        if missing:
            self.update_status(
                task["task_id"],
                state="failed",
                error=f"accuracy dependencies incomplete: {len(missing)} missing",
                attempts=0,
            )
            return False
        artifact_list = self.results_dir / "inputs" / f"{task['task_id']}.txt"
        artifact_list.parent.mkdir(parents=True, exist_ok=True)
        artifact_list.write_text(
            "\n".join(
                os.path.relpath(
                    self.artifact_path(candidate), artifact_list.parent
                )
                for candidate in source_tasks
            )
            + "\n"
        )
        output = self.artifact_path(task)
        command = [
            sys.executable,
            "-m",
            "siftkv.benchmarks.evaluate_accuracy",
            "--artifact-list", str(artifact_list),
            "--output", str(output),
        ]
        env = task_environment(
            None,
            expected_source,
            self.results_dir / "runtime" / "accuracy",
        )
        log_path = self.log_path(task, 1)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        self.update_status(task["task_id"], state="running", attempts=1, command=command)
        try:
            with log_path.open("w") as log:
                process = subprocess.Popen(
                    command,
                    cwd=Path(__file__).resolve().parents[3],
                    env=env,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    text=True,
                    start_new_session=True,
                )
                with self.lock:
                    self.active_processes[process.pid] = process
                try:
                    returncode = process.wait(timeout=self.timeout_s)
                except subprocess.TimeoutExpired:
                    self._terminate_process_group(process)
                    raise
                finally:
                    with self.lock:
                        self.active_processes.pop(process.pid, None)
            if self.stop_event.is_set():
                self.update_status(task["task_id"], state="interrupted")
                return False
            if returncode != 0:
                raise RuntimeError(f"accuracy process exited with code {returncode}")
            validate_task_output(
                {
                    **task,
                    "source_snapshot_hash": expected_source,
                },
                output,
                None,
            )
        except Exception as error:
            self.update_status(
                task["task_id"], state="failed", error=f"{type(error).__name__}: {error}"
            )
            return False
        self.update_status(
            task["task_id"], state="succeeded", error=None, artifact=str(output)
        )
        return True

def select_tasks(manifest: dict, groups: set[str] | None, task_ids: set[str] | None) -> list[dict]:
    tasks = manifest["tasks"]
    if groups:
        tasks = [task for task in tasks if groups.intersection(task["groups"])]
    if task_ids:
        tasks = [task for task in tasks if task["task_id"] in task_ids]
    return tasks
