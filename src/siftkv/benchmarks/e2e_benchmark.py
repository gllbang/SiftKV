#!/usr/bin/env python
"""Run one reproducible end-to-end experiment leaf."""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import time
from pathlib import Path

if mp.get_start_method(allow_none=True) != "spawn":
    mp.set_start_method("spawn", force=True)

from siftkv.config import FastTTSConfig, SearchConfig, SiftKVConfig
from siftkv.fasttts import FastTTS
from siftkv.benchmarks.benchmark_metadata import (
    model_revision,
    PeakResourceSampler,
    sanitize_metadata,
    software_versions,
    stable_config_hash,
    validate_formal_e2e_run,
    validate_physical_gpu,
)
from siftkv.benchmarks.dataset_utils import load_dataset_for_benchmarking


GENERATOR = "checkpoints/Qwen2.5-Math-1.5B-Instruct"
VERIFIER = "checkpoints/Skywork-o1-Open-PRM-Qwen-2.5-1.5B"
QUESTION = (
    "A store has 24 apples. It sells 9 apples and then receives 5 more. "
    "How many apples does the store have now?"
)
WARMUP_QUESTION = "If a box contains 7 red balls and 5 blue balls, how many balls are there?"


def materialization_policy(mode: str) -> str:
    if mode in {"lmcache", "store_all"}:
        return "store_all"
    if mode == "recompute_winners":
        return mode
    return "retain_frontier"


def normalize_stop_delimiter(value: str) -> str:
    """Accept the documented CLI spelling without changing manifest values."""
    return "\n\n" if value == r"\n\n" else value


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--mode",
        choices=[
            "vllm_tts",
            "baseline",
            "native_step_ledger",
            "lmcache",
            "siftkv",
            "no_continuation_ledger",
            "store_all",
            "recompute_winners",
            "no_ancestry_coalescing",
        ],
        required=True,
    )
    parser.add_argument("--approach", default="beam_search")
    parser.add_argument("--n", type=int, default=4)
    parser.add_argument("--beam-width", type=int, default=4)
    parser.add_argument("--iterations", type=int, default=2)
    parser.add_argument("--max-tokens", type=int, default=128)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-p", type=float, default=1.0)
    parser.add_argument("--stop", default="\n\n")
    parser.add_argument("--no-stop", action="store_true")
    parser.add_argument(
        "--agg-strategy", choices=["last", "min", "prod", "mean"], default="last"
    )
    parser.add_argument("--lookahead", type=int, default=0)
    parser.add_argument("--generator", default=GENERATOR)
    parser.add_argument("--verifier", default=VERIFIER)
    parser.add_argument("--question", default=None)
    parser.add_argument("--dataset-path", type=Path, default=None)
    parser.add_argument("--problem-index", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--warmups", type=int, default=0)
    parser.add_argument("--full-fasttts", action="store_true")
    parser.add_argument(
        "--formal",
        action="store_true",
        help="enforce the paper-comparison backend and FastTTS feature contract",
    )
    parser.add_argument("--generator-memory", type=float, default=0.30)
    parser.add_argument("--verifier-memory", type=float, default=0.30)
    parser.add_argument("--arena-pages", type=int, default=512)
    parser.add_argument("--wave-token-capacity", type=int, default=2048)
    parser.add_argument("--workspace-mb", type=int, default=128)
    parser.add_argument("--lmcache-capacity-gb", type=float, default=8.0)
    parser.add_argument(
        "--continuation-payload-budget-gb", type=float, default=4.0
    )
    parser.add_argument("--fixed-linear-rows", type=int, default=4096)
    parser.add_argument("--trie-payload-min-candidates", type=int, default=64)
    parser.add_argument(
        "--exact-first-materialization",
        choices=("kv", "token_only"),
        default="kv",
    )
    parser.add_argument(
        "--exact-refiner", choices=["trie", "native"], default="trie"
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.set_defaults(offload_enabled=False, exact_score_batch_tokens=None)
    return parser.parse_args()


def resolve_question(args: argparse.Namespace) -> tuple[str, dict]:
    if args.question is not None:
        return args.question, {"source": "command_line", "id": None, "answer": None}
    if args.dataset_path is None:
        return QUESTION, {"source": "built_in", "id": "arithmetic", "answer": "20"}
    problems = load_dataset_for_benchmarking(
        str(args.dataset_path), "test", limit=args.problem_index + 1
    )
    if args.problem_index < 0 or args.problem_index >= len(problems):
        raise IndexError(
            f"problem index {args.problem_index} is outside {len(problems)} loaded rows"
        )
    problem = problems[args.problem_index]
    return problem["prompt"], {
        "source": args.dataset_path.as_posix(),
        "id": problem["id"],
        "answer": problem["reference_answer"],
    }


def validate_args(args: argparse.Namespace) -> None:
    if args.repeats <= 0 or args.warmups < 0:
        raise ValueError("--repeats must be positive and --warmups non-negative")
    if not 0.0 < args.top_p <= 1.0:
        raise ValueError("--top-p must be in (0, 1]")


def build_configs(
    args: argparse.Namespace,
) -> tuple[str | None, SearchConfig, FastTTSConfig]:
    stop = None if args.no_stop else normalize_stop_delimiter(args.stop)
    search_config = SearchConfig(
        approach=args.approach,
        n=args.n,
        beam_width=args.beam_width,
        num_iterations=args.iterations,
        max_tokens=args.max_tokens,
        temperature=args.temperature,
        top_p=args.top_p,
        stop=stop,
        batch_size=1,
        agg_strategy=args.agg_strategy,
        lookahead=args.lookahead,
    )
    config = FastTTSConfig(
        generator_vllm_config={
            "model": args.generator,
            "max_model_len": 4096,
            "gpu_memory_utilization": args.generator_memory,
            "tensor_parallel_size": 1,
            "swap_space": 0,
            "enable_prefix_caching": True,
            "enforce_eager": True,
            "seed": args.seed,
            "disable_log_stats": False,
        },
        verifier_vllm_config={
            "model": args.verifier,
            "max_model_len": 4096,
            "gpu_memory_utilization": args.verifier_memory,
            "tensor_parallel_size": 1,
            "swap_space": 0,
            "enable_prefix_caching": True,
            "enforce_eager": True,
            "seed": args.seed,
            "disable_log_stats": False,
        },
        search_config=search_config,
        temperature=args.temperature,
        top_p=args.top_p,
        max_tokens=args.max_tokens,
        spec_beam_extension=args.full_fasttts,
        offload_enabled=False,
        prefix_aware_scheduling=args.full_fasttts,
        apc_ledger=args.mode in {"vllm_tts", "baseline"},
        native_step_ledger=args.mode == "native_step_ledger",
        siftkv=SiftKVConfig(
            enabled=args.mode not in {
                "vllm_tts", "baseline", "native_step_ledger"
            },
            wave_token_capacity=args.wave_token_capacity,
            suffix_arena_pages=args.arena_pages,
            block_size=16,
            policy=materialization_policy(args.mode),
            continuation_ledger=args.mode != "no_continuation_ledger",
            ancestry_coalescing=(
                args.mode not in {"no_ancestry_coalescing", "lmcache"}
            ),
            flashinfer_workspace_mb=args.workspace_mb,
            canonical_fixed_shape=False,
            fixed_linear_rows=args.fixed_linear_rows,
            exact_refiner=args.exact_refiner,
            trie_payload_min_candidates=args.trie_payload_min_candidates,
            exact_first_materialization=args.exact_first_materialization,
            exact_score_batch_tokens=None,
            continuation_payload_budget_gb=(
                args.continuation_payload_budget_gb
            ),
            payload_backend=(
                "lmcache" if args.mode == "lmcache" else "torch"
            ),
            lmcache_capacity_gb=args.lmcache_capacity_gb,
        ),
    )
    return stop, search_config, config


def initialize_fasttts(args: argparse.Namespace) -> tuple[FastTTS, float]:
    validate_args(args)
    _, _, config = build_configs(args)
    fasttts = FastTTS(config)
    started = time.perf_counter()
    fasttts.initialize()
    return fasttts, time.perf_counter() - started


def execute_e2e(
    args: argparse.Namespace,
    fasttts: FastTTS,
    *,
    initialization_s: float,
) -> dict:
    validate_args(args)
    physical_gpu = validate_physical_gpu()
    source_snapshot_hash = os.environ.get("SIFTKV_SOURCE_SNAPSHOT_HASH")
    attention_backend = validate_formal_e2e_run(
        formal_run=args.formal,
        full_fasttts=args.full_fasttts,
        benchmark_mode=("vllm_tts" if args.mode == "vllm_tts" else "fasttts"),
    )
    if args.formal and not source_snapshot_hash:
        raise RuntimeError("formal runs require SIFTKV_SOURCE_SNAPSHOT_HASH")
    question, problem_metadata = resolve_question(args)
    stop, search_config, config = build_configs(args)
    leaf_started = time.perf_counter()
    pre_leaf_task_state_reset = fasttts.reset_task_state(args.seed)
    warmup_runs = []
    for warmup in range(args.warmups):
        warmup_start = time.perf_counter()
        fasttts.search([WARMUP_QUESTION], search_config=search_config)
        warmup_runs.append({
            "warmup": warmup,
            "wall_s": time.perf_counter() - warmup_start,
        })
    post_warmup_prefix_cache_reset = (
        fasttts.reset_task_state(args.seed) if args.warmups else None
    )
    runs = []
    for repeat in range(args.repeats):
        cache_reset = fasttts.reset_task_state(args.seed)
        with PeakResourceSampler(physical_gpu) as resource_sampler:
            start = time.perf_counter()
            results = fasttts.search([question], search_config=search_config)
            search_wall_s = time.perf_counter() - start
        resource_usage = resource_sampler.snapshot()
        runtime_metrics = results.get("siftkv_metrics", {})
        resource_usage.update({
            "method_peak_host_payload_bytes": runtime_metrics.get(
                "peak_host_payload_bytes", 0
            ),
            "method_peak_pinned_host_bytes": runtime_metrics.get(
                "peak_pinned_host_bytes", 0
            ),
        })
        runs.append({
            "repeat": repeat,
            "pre_run_prefix_cache_reset": cache_reset,
            "search_wall_s": search_wall_s,
            "resource_usage": resource_usage,
            "results": results,
        })
    comparison_config = {
            "approach": args.approach,
            "problem": problem_metadata,
            "question": question,
            "generator": config.generator_vllm_config["model"],
            "verifier": config.verifier_vllm_config["model"],
            "n": args.n,
            "beam_width": args.beam_width,
            "iterations": args.iterations,
            "max_tokens": args.max_tokens,
            "temperature": args.temperature,
            "top_p": args.top_p,
            "stop": stop,
            "lookahead": args.lookahead,
            "batch_size": 1,
            "agg_strategy": args.agg_strategy,
            "seed": args.seed,
            "full_fasttts": args.full_fasttts,
            "generator_memory": args.generator_memory,
            "verifier_memory": args.verifier_memory,
            "formal_run": args.formal,
            "vllm_attention_backend": attention_backend,
        }
    method_config = {
            "mode": args.mode,
            "arena_pages": args.arena_pages,
            "wave_token_capacity": args.wave_token_capacity,
            "workspace_mb": args.workspace_mb,
            "lmcache_capacity_gb": args.lmcache_capacity_gb,
            "continuation_payload_budget_gb": (
                args.continuation_payload_budget_gb
            ),
            "fixed_linear_rows": args.fixed_linear_rows,
            "exact_refiner": args.exact_refiner,
            "exact_first_materialization": args.exact_first_materialization,
        }
    run_config = {**comparison_config, **method_config}
    payload = {
            "schema_version": 8,
            "mode": args.mode,
            "reward_semantics": (
                "math_shepherd_lm_head_token_logits"
                if args.verifier.rstrip("/").endswith(
                    "math-shepherd-mistral-7b-prm"
                )
                else "model_native_reward_head"
            ),
            "reward_token_ids": (
                [648, 387]
                if args.verifier.rstrip("/").endswith(
                    "math-shepherd-mistral-7b-prm"
                )
                else None
            ),
            "formal_run": args.formal,
            "formal_contract": (
                "vllm_tts" if args.mode == "vllm_tts" else "fasttts"
            ),
            "physical_gpu": physical_gpu,
            "vllm_attention_backend": attention_backend,
            "approach": args.approach,
            "question": question,
            "problem": problem_metadata,
            "generator": config.generator_vllm_config["model"],
            "verifier": config.verifier_vllm_config["model"],
            "n": args.n,
            "beam_width": args.beam_width,
            "iterations": args.iterations,
            "max_tokens": args.max_tokens,
            "temperature": args.temperature,
            "top_p": args.top_p,
            "stop": stop,
            "batch_size": 1,
            "agg_strategy": args.agg_strategy,
            "lookahead": args.lookahead,
            "seed": args.seed,
            "full_fasttts": args.full_fasttts,
            "generator_memory": args.generator_memory,
            "verifier_memory": args.verifier_memory,
            "arena_pages": args.arena_pages,
            "wave_token_capacity": args.wave_token_capacity,
            "workspace_mb": args.workspace_mb,
            "lmcache_capacity_gb": args.lmcache_capacity_gb,
            "continuation_payload_budget_gb": (
                args.continuation_payload_budget_gb
            ),
            "fixed_linear_rows": args.fixed_linear_rows,
            "exact_refiner": args.exact_refiner,
            "exact_first_materialization": args.exact_first_materialization,
            "comparison_config_hash": stable_config_hash(comparison_config),
            "config_hash": stable_config_hash(run_config),
            "comparison_config": comparison_config,
            "run_config": run_config,
            "software_versions": software_versions(),
            "source_snapshot_hash": source_snapshot_hash,
            "model_revisions": {
                "generator": model_revision(config.generator_vllm_config["model"]),
                "verifier": model_revision(config.verifier_vllm_config["model"]),
            },
            "initialization_s": initialization_s,
            "pre_leaf_task_state_reset": pre_leaf_task_state_reset,
            "warmup_runs": warmup_runs,
            "post_warmup_prefix_cache_reset": post_warmup_prefix_cache_reset,
            "runs": runs,
        }
    payload["leaf_wall_s"] = time.perf_counter() - leaf_started
    payload = sanitize_metadata(payload)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(args.output.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2) + "\n")
    temporary.replace(args.output)
    return payload


def main() -> None:
    args = parse_args()
    fasttts, initialization_s = initialize_fasttts(args)
    try:
        payload = execute_e2e(
            args,
            fasttts,
            initialization_s=initialization_s,
        )
        results = payload["runs"][-1]["results"]
        print(json.dumps({
            "mode": args.mode,
            "initialization_s": initialization_s,
            "search_wall_s": payload["runs"][-1]["search_wall_s"],
            "pred": results.get("pred"),
            "generator_latency_s": results.get("total_generator_latency_s"),
            "verifier_latency_s": results.get("total_verifier_latency_s"),
        }))
    finally:
        fasttts.shutdown()


if __name__ == "__main__":
    main()
