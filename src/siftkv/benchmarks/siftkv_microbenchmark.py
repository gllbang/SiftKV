#!/usr/bin/env python
"""Real-model prefill versus host-KV continuation microbenchmark."""

from __future__ import annotations

import argparse
import gc
import json
import os
import platform
import statistics
import time
from fractions import Fraction
from pathlib import Path
from types import SimpleNamespace

import torch

from siftkv.benchmarks.benchmark_metadata import (
    model_revision,
    sanitize_metadata,
    software_versions,
)

from siftkv.continuation_store import ContinuationStore
from siftkv.protocol import CandidateSpec, ReducerSpec
from siftkv.config import SearchConfig
from siftkv.pooling_adapters import make_pooling_adapter
from siftkv.runtime import SelectionRuntime
from siftkv.score_ledger import ScoreLedger
from siftkv.suffix_arena import SuffixArena
from siftkv.telemetry import RuntimeTelemetry
from siftkv.wave_planner import WavePlanner
from siftkv.worker import IncrementalPRMBackend

from siftkv.benchmarks.benchmark_metadata import (
    summarize_timing_samples,
    validate_physical_gpu,
)
from siftkv.benchmarks.lmcache_layerwise_store import LMCacheLayerwiseStore


DEFAULT_MODEL = "checkpoints/math-shepherd-mistral-7b-prm"
LMCACHE_WAVE_TOKEN_CAPACITY = 2048
DEFAULT_LMCACHE_CAPACITY_GB = 8.0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument(
        "--histories", type=int, nargs="+", default=[256, 512, 1024, 2048, 3072]
    )
    parser.add_argument(
        "--suffixes", type=int, nargs="+", default=[16, 32, 64, 128, 256]
    )
    parser.add_argument(
        "--candidates", type=int, nargs="+", default=[32, 64, 128, 256, 512]
    )
    parser.add_argument(
        "--survivor-ratios", nargs="+", default=["1/2", "1/4", "1/8"]
    )
    parser.add_argument("--design", choices=["ofat", "cartesian"], default="ofat")
    parser.add_argument("--repeats", type=int, default=50)
    parser.add_argument("--warmups", type=int, default=10)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--arena-pages", type=int, default=512)
    parser.add_argument("--workspace-mb", type=int, default=64)
    parser.add_argument("--wave-token-capacity", type=int, default=4096)
    parser.add_argument(
        "--lmcache-capacity-gb", type=float, default=DEFAULT_LMCACHE_CAPACITY_GB
    )
    parser.add_argument("--max-batch-tokens", type=int, default=8192)
    parser.add_argument("--bootstrap-samples", type=int, default=10_000)
    parser.add_argument("--cell-indices", type=int, nargs="+")
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def parse_survivor_ratios(values: list[str]) -> list[Fraction]:
    ratios = [Fraction(value) for value in values]
    if not ratios or any(ratio <= 0 or ratio > 1 for ratio in ratios):
        raise ValueError("survivor ratios must be in (0, 1]")
    return ratios


def build_experiment_cells(
    histories: list[int],
    suffixes: list[int],
    candidates: list[int],
    survivor_ratios: list[Fraction],
    *,
    design: str,
) -> list[tuple[int, int, int, Fraction]]:
    default = (1024, 64, 128, Fraction(1, 4))
    if design == "cartesian":
        cells = {
            (history, suffix, candidate, ratio)
            for history in histories
            for suffix in suffixes
            for candidate in candidates
            for ratio in survivor_ratios
        }
    elif design == "ofat":
        cells = {default}
        cells.update((value, default[1], default[2], default[3]) for value in histories)
        cells.update((default[0], value, default[2], default[3]) for value in suffixes)
        cells.update((default[0], default[1], value, default[3]) for value in candidates)
        cells.update((default[0], default[1], default[2], value) for value in survivor_ratios)
        for history in (min(histories), max(histories)):
            for candidate in (min(candidates), max(candidates)):
                cells.add((history, default[1], candidate, default[3]))
    else:
        raise ValueError(f"unknown microbenchmark design: {design}")
    return sorted(cells, key=lambda cell: (cell[0], cell[1], cell[2], cell[3]))


def select_experiment_cells(
    cells: list[tuple[int, int, int, Fraction]],
    cell_indices: list[int] | None,
) -> tuple[list[tuple[int, int, int, Fraction]], list[int]]:
    indices = list(range(len(cells))) if cell_indices is None else cell_indices
    if not indices or len(indices) != len(set(indices)):
        raise ValueError("cell indices must be non-empty and unique")
    if any(index < 0 or index >= len(cells) for index in indices):
        raise ValueError("cell index is outside the declared design")
    return [cells[index] for index in indices], list(indices)


def synchronize() -> None:
    torch.cuda.synchronize()


def score_batch_last(backend: IncrementalPRMBackend, outputs) -> list[float]:
    with torch.inference_mode():
        hidden = outputs.last_hidden_state[:, -1]
        if backend.kind == "skywork":
            return list(backend._skywork_scores(backend.model.v_head(hidden)))
        return [
            float(value) for value in backend._math_shepherd_scores(hidden).cpu()
        ]


def batch_size_for(sequence_tokens: int, max_batch_tokens: int, count: int) -> int:
    if min(sequence_tokens, max_batch_tokens, count) <= 0:
        raise ValueError("batch dimensions must be positive")
    return min(count, max(1, max_batch_tokens // sequence_tokens))


def continuation_batch_size(
    root_tokens: int,
    suffix_tokens: int,
    max_batch_tokens: int,
    count: int,
) -> int:
    # Expanded parent KV remains resident for every candidate in the batch.
    return batch_size_for(root_tokens + suffix_tokens, max_batch_tokens, count)


def lmcache_wave_token_capacity(requested: int) -> int:
    return min(requested, LMCACHE_WAVE_TOKEN_CAPACITY)


def lmcache_capacity_bytes(capacity_gb: float) -> int:
    if capacity_gb <= 0:
        raise ValueError("LMCache capacity must be positive")
    return int(capacity_gb * 2**30)


def full_prefill_trial(backend, root_ids, suffixes, max_batch_tokens):
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    scores = []
    sequence_tokens = len(root_ids) + len(suffixes[0])
    batch_size = batch_size_for(sequence_tokens, max_batch_tokens, len(suffixes))
    synchronize()
    cuda_start = torch.cuda.Event(enable_timing=True)
    cuda_end = torch.cuda.Event(enable_timing=True)
    start = time.perf_counter()
    cuda_start.record()
    for offset in range(0, len(suffixes), batch_size):
        batch = suffixes[offset:offset + batch_size]
        input_ids = torch.tensor(
            [root_ids + suffix for suffix in batch],
            dtype=torch.long,
            device=backend.device,
        )
        with torch.inference_mode():
            outputs = backend._forward(input_ids, past_key_values=None)
        scores.extend(score_batch_last(backend, outputs))
        del input_ids, outputs
    cuda_end.record()
    synchronize()
    elapsed = time.perf_counter() - start
    cuda_ms = cuda_start.elapsed_time(cuda_end)
    peak = torch.cuda.max_memory_allocated()
    return elapsed, cuda_ms, peak, scores


def continuation_trial(
    backend, store, root_handle, root_len, suffixes, k, max_batch_tokens
):
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    backend.telemetry = RuntimeTelemetry()
    scores = []
    batch_size = continuation_batch_size(
        root_len,
        len(suffixes[0]),
        max_batch_tokens,
        len(suffixes),
    )
    synchronize()
    cuda_start = torch.cuda.Event(enable_timing=True)
    cuda_end = torch.cuda.Event(enable_timing=True)
    start = time.perf_counter()
    parent_cache = backend._restore_parent_cache(store, root_handle, root_len)
    cuda_start.record()
    for offset in range(0, len(suffixes), batch_size):
        batch = suffixes[offset:offset + batch_size]
        input_ids = torch.tensor(batch, dtype=torch.long, device=backend.device)
        expanded_parent = tuple(
            (
                key.expand(len(batch), *key.shape[1:]),
                value.expand(len(batch), *value.shape[1:]),
            )
            for key, value in parent_cache
        )
        with torch.inference_mode():
            outputs = backend._forward(input_ids, past_key_values=expanded_parent)
        scores.extend(score_batch_last(backend, outputs))
        backend.telemetry.add(
            "linear_tokens_processed", len(batch) * len(batch[0])
        )
        del input_ids, outputs, expanded_parent

    survivor_ids = sorted(
        range(len(scores)), key=lambda index: (-scores[index], index)
    )[:k]
    cuda_end.record()
    synchronize()
    elapsed = time.perf_counter() - start
    cuda_ms = cuda_start.elapsed_time(cuda_end)
    peak = torch.cuda.max_memory_allocated()
    telemetry = backend.telemetry.snapshot(synchronize_cuda=True)
    del parent_cache
    backend.telemetry = None
    return elapsed, cuda_ms, peak, scores, survivor_ids, telemetry


def streamed_trial(
    backend,
    store,
    root_handle,
    root_len,
    suffixes,
    k,
    arena_pages,
    wave_token_capacity,
    *,
    ancestry_coalescing,
):
    streamed_runner = backend.layer_streamed_runner
    if streamed_runner is None:
        raise RuntimeError("layer-streamed executor is not configured")
    streamed_runner.ancestry_coalescing = ancestry_coalescing
    arena = SuffixArena(arena_pages, streamed_runner.block_size)
    trial_parent = store.retain_handle(root_handle)
    parent_ids = store.materialize_tokens(root_handle)
    encoded = {}
    candidates = []
    for candidate_id, suffix in enumerate(suffixes):
        marker = root_len + len(suffix) - 1
        encoded[str(candidate_id)] = (parent_ids + suffix, (marker,))
        candidates.append(CandidateSpec(
            candidate_id,
            trial_parent.handle_id,
            str(candidate_id),
            str(candidate_id),
            selection_marker_count=1,
        ))
    telemetry = RuntimeTelemetry()
    backend.telemetry = telemetry
    runtime = SelectionRuntime(
        store,
        arena,
        WavePlanner(wave_token_capacity, arena_pages),
        lambda text: encoded[text],
        lambda wave, prepared, states: backend.score_wave(
            store, wave, prepared, states
        ),
        telemetry=telemetry,
        policy="retain_frontier",
        continuation_ledger=True,
        commit=lambda candidate, ledger, state: backend.commit_survivor(
            store, candidate, ledger, state
        ),
        commit_batch=lambda prepared, ledgers, states: backend.commit_survivors(
            store, prepared, ledgers, states
        ),
        ancestry_coalescing=ancestry_coalescing,
    )

    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    synchronize()
    cuda_start = torch.cuda.Event(enable_timing=True)
    cuda_end = torch.cuda.Event(enable_timing=True)
    start = time.perf_counter()
    cuda_start.record()
    result = runtime.score_select(
        candidates,
        ReducerSpec.global_topk(k),
        "last",
        config_fingerprint=store.get_handle(root_handle).config_fingerprint,
    )
    cuda_end.record()
    synchronize()
    elapsed = time.perf_counter() - start
    cuda_ms = cuda_start.elapsed_time(cuda_end)
    peak = torch.cuda.max_memory_allocated()
    scores = [result.aggregate_scores[index] for index in range(len(candidates))]
    survivor_ids = list(result.selected_candidate_ids)
    runtime_stats = dict(result.runtime_stats)
    for handle_id in result.child_handles.values():
        store.release_handle(handle_id)
    backend.telemetry = None
    del runtime, candidates, result
    return elapsed, cuda_ms, peak, scores, survivor_ids, runtime_stats


def percentile_median(values):
    return statistics.median(values)


def atomic_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(sanitize_metadata(payload), indent=2) + "\n")
    temporary.replace(path)


def cell_key(cell: tuple[int, int, int, Fraction] | dict) -> tuple[int, int, int, str]:
    if isinstance(cell, dict):
        return (
            int(cell["history_tokens"]),
            int(cell["suffix_tokens"]),
            int(cell["candidate_count"]),
            str(cell["survivor_ratio"]),
        )
    history, suffix, candidates, ratio = cell
    return history, suffix, candidates, str(ratio)


def main() -> None:
    args = parse_args()
    validate_physical_gpu()
    if args.repeats <= 0 or args.warmups < 0:
        raise ValueError("--repeats must be positive and --warmups non-negative")
    if args.bootstrap_samples <= 0:
        raise ValueError("--bootstrap-samples must be positive")
    if args.wave_token_capacity <= 0 or args.max_batch_tokens <= 0:
        raise ValueError("wave and batch token capacities must be positive")
    lmcache_capacity = lmcache_capacity_bytes(args.lmcache_capacity_gb)
    if any(value <= 0 for value in args.histories + args.suffixes + args.candidates):
        raise ValueError("benchmark dimensions must be positive")
    survivor_ratios = parse_survivor_ratios(args.survivor_ratios)
    all_cells = build_experiment_cells(
        args.histories,
        args.suffixes,
        args.candidates,
        survivor_ratios,
        design=args.design,
    )
    cells, cell_indices = select_experiment_cells(
        all_cells, args.cell_indices
    )

    backend = IncrementalPRMBackend(args.model)
    backend.configure_executor(SimpleNamespace(
        executor="layer_streamed_flashinfer",
        suffix_arena_pages=args.arena_pages,
        block_size=16,
        flashinfer_workspace_mb=args.workspace_mb,
        continuation_ledger=True,
        ancestry_coalescing=True,
    ))
    generator = torch.Generator(device="cpu").manual_seed(args.seed)
    vocab_size = int(backend.model.config.vocab_size)
    result_metadata = {
        "schema_version": 9,
        "executor_backend": "flashinfer",
        "siftkv_measurement_scope": "raw_layer_streamed_kernel_path",
        "siftkv_exact_selection_validation": "paired_vllm_e2e_trace",
        "vllm_attention_backend": os.environ.get("VLLM_ATTENTION_BACKEND"),
        "systems": [
            "full_prefill",
            "native_step_ledger",
            "lmcache_layerwise",
            "siftkv_layer_streamed",
        ],
        "model": backend.model_path,
        "model_revision": model_revision(backend.model_path),
        "software_versions": software_versions(),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "transformers": __import__("transformers").__version__,
        "device": torch.cuda.get_device_name(0),
        "cuda_visible_devices": os.environ["CUDA_VISIBLE_DEVICES"],
        "python": platform.python_version(),
        "source_snapshot_hash": os.environ.get("SIFTKV_SOURCE_SNAPSHOT_HASH"),
        "repeats": args.repeats,
        "warmups": args.warmups,
        "bootstrap_samples": args.bootstrap_samples,
        "seed": args.seed,
        "arena_pages": args.arena_pages,
        "workspace_mb": args.workspace_mb,
        "wave_token_capacity": args.wave_token_capacity,
        "lmcache_wave_token_capacity": lmcache_wave_token_capacity(
            args.wave_token_capacity
        ),
        "lmcache_capacity_gb": args.lmcache_capacity_gb,
        "max_batch_tokens": args.max_batch_tokens,
        "histories": args.histories,
        "suffixes": args.suffixes,
        "candidate_counts": args.candidates,
        "survivor_ratios": [str(value) for value in survivor_ratios],
        "design": args.design,
        "cell_indices": cell_indices,
        "total_cell_count": len(all_cells),
        "cells": [
            {
                "history_tokens": history,
                "suffix_tokens": suffix,
                "candidate_count": candidate,
                "survivor_ratio": str(ratio),
            }
            for history, suffix, candidate, ratio in cells
        ],
    }
    records = []
    if args.output.is_file():
        checkpoint = json.loads(args.output.read_text())
        identity_fields = (
            "schema_version", "model", "source_snapshot_hash", "repeats",
            "warmups", "bootstrap_samples", "seed", "arena_pages",
            "workspace_mb", "wave_token_capacity", "lmcache_capacity_gb",
            "max_batch_tokens", "histories", "suffixes", "candidate_counts",
            "survivor_ratios", "design", "cell_indices", "total_cell_count",
            "cells",
        )
        mismatches = {
            field: (checkpoint.get(field), result_metadata[field])
            for field in identity_fields
            if checkpoint.get(field) != result_metadata[field]
        }
        if mismatches:
            raise ValueError(f"microbenchmark checkpoint mismatch: {mismatches}")
        records = list(checkpoint.get("records", []))
        expected_prefix = [cell_key(cell) for cell in cells[:len(records)]]
        if [cell_key(record) for record in records] != expected_prefix:
            raise ValueError("microbenchmark checkpoint is not a completed cell prefix")
    completed_cells = {cell_key(record) for record in records}

    def result_payload() -> dict:
        return {**result_metadata, "records": records}

    try:
        # Warm the model and CUDA libraries before collecting measurements.
        warm_ids = torch.randint(0, vocab_size, (1, 16), generator=generator).to("cuda")
        with torch.inference_mode():
            warm_outputs = backend._forward(warm_ids, None)
            if backend.kind == "skywork":
                backend.model.v_head(warm_outputs.last_hidden_state[:, -1:])
            else:
                _ = backend._math_shepherd_scores(
                    warm_outputs.last_hidden_state[:, -1]
                )
        del warm_ids, warm_outputs
        synchronize()

        for history in sorted({cell[0] for cell in cells}):
            root_ids = tuple(
                torch.randint(0, vocab_size, (history,), generator=generator).tolist()
            )
            backend.telemetry = RuntimeTelemetry()
            synchronize()
            root_start = time.perf_counter()
            root_payload = backend.root_prefill(root_ids)
            synchronize()
            root_prefill_s = time.perf_counter() - root_start
            root_d2h_bytes = backend.telemetry.snapshot().get("d2h_bytes", 0)
            backend.telemetry = None

            adapter = make_pooling_adapter(
                backend.model_path,
                backend.tokenizer,
                "microbenchmark",
                SearchConfig().system_prompt,
            )
            store = ContinuationStore()
            root = store.create_root(
                root_ids,
                ScoreLedger(),
                adapter.config_fingerprint,
                layer_payloads=root_payload,
            )
            root_payload_bytes = sum(
                tensor.numel() * tensor.element_size()
                for payload in root_payload.values()
                for tensor in payload
            )
            lmcache = LMCacheLayerwiseStore(
                backend.model_path,
                lmcache_capacity,
            )
            lmcache_store = ContinuationStore(payload_store=lmcache)
            lmcache_root = lmcache_store.create_root(
                root_ids,
                ScoreLedger(),
                adapter.config_fingerprint,
                layer_payloads=root_payload,
            )

            history_cells = [cell for cell in cells if cell[0] == history]
            for _, suffix_len, candidate_count, survivor_ratio in history_cells:
                    survivor_product = candidate_count * survivor_ratio
                    if survivor_product.denominator != 1:
                        raise ValueError(
                            "candidate count times survivor ratio must be an integer"
                        )
                    k = int(survivor_product)
                    suffix_ids = [
                        tuple(
                            torch.randint(
                                0,
                                vocab_size,
                                (suffix_len,),
                                generator=generator,
                            ).tolist()
                        )
                        for _ in range(candidate_count)
                    ]
                    if (
                        history,
                        suffix_len,
                        candidate_count,
                        str(survivor_ratio),
                    ) in completed_cells:
                        continue
                    _, _, _, canonical_scores = full_prefill_trial(
                        backend, root_ids, suffix_ids, max_batch_tokens=1
                    )
                    for _ in range(args.warmups):
                        full_prefill_trial(
                            backend, root_ids, suffix_ids, args.max_batch_tokens
                        )
                        continuation_trial(
                            backend,
                            store,
                            root.handle_id,
                            history,
                            suffix_ids,
                            k,
                            args.max_batch_tokens,
                        )
                        streamed_trial(
                            backend,
                            store,
                            root.handle_id,
                            history,
                            suffix_ids,
                            k,
                            args.arena_pages,
                            args.wave_token_capacity,
                            ancestry_coalescing=True,
                        )
                        streamed_trial(
                            backend,
                            lmcache_store,
                            lmcache_root.handle_id,
                            history,
                            suffix_ids,
                            k,
                            args.arena_pages,
                            lmcache_wave_token_capacity(args.wave_token_capacity),
                            ancestry_coalescing=False,
                        )
                    full_runs = []
                    native_runs = []
                    streamed_runs = []
                    lmcache_runs = []
                    full_cuda_runs = []
                    native_cuda_runs = []
                    streamed_cuda_runs = []
                    lmcache_cuda_runs = []
                    full_peaks = []
                    native_peaks = []
                    streamed_peaks = []
                    lmcache_peaks = []
                    native_max_errors = []
                    native_mean_errors = []
                    native_agreements = []
                    streamed_max_errors = []
                    streamed_mean_errors = []
                    streamed_agreements = []
                    lmcache_max_errors = []
                    lmcache_mean_errors = []
                    lmcache_agreements = []
                    native_telemetry_runs = []
                    streamed_telemetry_runs = []
                    lmcache_telemetry_runs = []
                    for _ in range(args.repeats):
                        full_s, full_cuda_ms, full_peak, full_scores = full_prefill_trial(
                            backend, root_ids, suffix_ids, args.max_batch_tokens
                        )
                        (
                            native_s,
                            native_cuda_ms,
                            native_peak,
                            native_scores,
                            native_topk,
                            native_telemetry,
                        ) = continuation_trial(
                            backend,
                            store,
                            root.handle_id,
                            history,
                            suffix_ids,
                            k,
                            args.max_batch_tokens,
                        )
                        (
                            streamed_s,
                            streamed_cuda_ms,
                            streamed_peak,
                            streamed_scores,
                            streamed_topk,
                            streamed_telemetry,
                        ) = streamed_trial(
                            backend,
                            store,
                            root.handle_id,
                            history,
                            suffix_ids,
                            k,
                            args.arena_pages,
                            args.wave_token_capacity,
                            ancestry_coalescing=True,
                        )
                        (
                            lmcache_s,
                            lmcache_cuda_ms,
                            lmcache_peak,
                            lmcache_scores,
                            lmcache_topk,
                            lmcache_telemetry,
                        ) = streamed_trial(
                            backend,
                            lmcache_store,
                            lmcache_root.handle_id,
                            history,
                            suffix_ids,
                            k,
                            args.arena_pages,
                            lmcache_wave_token_capacity(args.wave_token_capacity),
                            ancestry_coalescing=False,
                        )
                        full_topk = sorted(
                            range(candidate_count),
                            key=lambda index: (-canonical_scores[index], index),
                        )[:k]
                        native_errors = [
                            abs(left - right)
                            for left, right in zip(canonical_scores, native_scores)
                        ]
                        streamed_errors = [
                            abs(left - right)
                            for left, right in zip(canonical_scores, streamed_scores)
                        ]
                        lmcache_errors = [
                            abs(left - right)
                            for left, right in zip(canonical_scores, lmcache_scores)
                        ]
                        full_runs.append(full_s)
                        native_runs.append(native_s)
                        streamed_runs.append(streamed_s)
                        lmcache_runs.append(lmcache_s)
                        full_cuda_runs.append(full_cuda_ms)
                        native_cuda_runs.append(native_cuda_ms)
                        streamed_cuda_runs.append(streamed_cuda_ms)
                        lmcache_cuda_runs.append(lmcache_cuda_ms)
                        full_peaks.append(full_peak)
                        native_peaks.append(native_peak)
                        streamed_peaks.append(streamed_peak)
                        lmcache_peaks.append(lmcache_peak)
                        native_max_errors.append(max(native_errors))
                        native_mean_errors.append(sum(native_errors) / len(native_errors))
                        native_agreements.append(
                            len(set(full_topk) & set(native_topk)) / k
                        )
                        streamed_max_errors.append(max(streamed_errors))
                        streamed_mean_errors.append(
                            sum(streamed_errors) / len(streamed_errors)
                        )
                        streamed_agreements.append(
                            len(set(full_topk) & set(streamed_topk)) / k
                        )
                        lmcache_max_errors.append(max(lmcache_errors))
                        lmcache_mean_errors.append(
                            sum(lmcache_errors) / len(lmcache_errors)
                        )
                        lmcache_agreements.append(
                            len(set(full_topk) & set(lmcache_topk)) / k
                        )
                        native_telemetry_runs.append(native_telemetry)
                        streamed_telemetry_runs.append(streamed_telemetry)
                        lmcache_telemetry_runs.append(lmcache_telemetry)

                    full_s = percentile_median(full_runs)
                    native_s = percentile_median(native_runs)
                    streamed_s = percentile_median(streamed_runs)
                    lmcache_s = percentile_median(lmcache_runs)
                    native_telemetry = native_telemetry_runs[
                        len(native_telemetry_runs) // 2
                    ]
                    streamed_telemetry = streamed_telemetry_runs[
                        len(streamed_telemetry_runs) // 2
                    ]
                    lmcache_telemetry = lmcache_telemetry_runs[
                        len(lmcache_telemetry_runs) // 2
                    ]
                    full_token_work = candidate_count * (history + suffix_len)
                    continuation_token_work = candidate_count * suffix_len
                    timing_samples_ms = {
                        "full_prefill": [value * 1000 for value in full_runs],
                        "native_step_ledger": [
                            value * 1000 for value in native_runs
                        ],
                        "siftkv_layer_streamed": [
                            value * 1000 for value in streamed_runs
                        ],
                        "lmcache_layerwise": [
                            value * 1000 for value in lmcache_runs
                        ],
                    }
                    cuda_timing_samples_ms = {
                        "full_prefill": full_cuda_runs,
                        "native_step_ledger": native_cuda_runs,
                        "siftkv_layer_streamed": streamed_cuda_runs,
                        "lmcache_layerwise": lmcache_cuda_runs,
                    }
                    point_seed = args.seed + len(records) * len(timing_samples_ms)
                    timing_summary_ms = {
                        name: summarize_timing_samples(
                            values,
                            bootstrap_samples=args.bootstrap_samples,
                            seed=point_seed + index,
                        )
                        for index, (name, values) in enumerate(
                            timing_samples_ms.items()
                        )
                    }
                    cuda_timing_summary_ms = {
                        name: summarize_timing_samples(
                            values,
                            bootstrap_samples=args.bootstrap_samples,
                            seed=point_seed + len(cuda_timing_samples_ms) + index,
                        )
                        for index, (name, values) in enumerate(
                            cuda_timing_samples_ms.items()
                        )
                    }
                    record = {
                        "history_tokens": history,
                        "suffix_tokens": suffix_len,
                        "candidate_count": candidate_count,
                        "survivor_count": k,
                        "survivor_ratio": str(survivor_ratio),
                        "correctness_reference": "sequential_full_prefill_batch1",
                        "root_prefill_ms": root_prefill_s * 1000,
                        "root_d2h_bytes": root_d2h_bytes,
                        "full_prefill_ms": full_s * 1000,
                        "native_step_ledger_ms": native_s * 1000,
                        "layer_streamed_ms": streamed_s * 1000,
                        "lmcache_layerwise_ms": lmcache_s * 1000,
                        "native_step_speedup": full_s / native_s,
                        "layer_streamed_speedup": full_s / streamed_s,
                        "lmcache_speedup": full_s / lmcache_s,
                        "siftkv_over_lmcache_speedup": lmcache_s / streamed_s,
                        "full_token_work": full_token_work,
                        "continuation_token_work": continuation_token_work,
                        "token_work_reduction": full_token_work / continuation_token_work,
                        "native_step_h2d_bytes": native_telemetry.get("h2d_bytes", 0),
                        "full_peak_allocated_bytes": int(percentile_median(full_peaks)),
                        "native_step_peak_allocated_bytes": int(
                            percentile_median(native_peaks)
                        ),
                        "layer_streamed_peak_allocated_bytes": int(
                            percentile_median(streamed_peaks)
                        ),
                        "lmcache_peak_allocated_bytes": int(
                            percentile_median(lmcache_peaks)
                        ),
                        "layer_streamed_h2d_bytes": streamed_telemetry.get(
                            "h2d_bytes", 0
                        ),
                        "lmcache_h2d_bytes": lmcache_telemetry.get("h2d_bytes", 0),
                        "layer_streamed_d2h_bytes": streamed_telemetry.get(
                            "d2h_bytes", 0
                        ),
                        "lmcache_d2h_bytes": lmcache_telemetry.get("d2h_bytes", 0),
                        "lmcache_live_host_bytes": lmcache.live_bytes,
                        "reward_max_abs_error": max(native_max_errors),
                        "reward_mean_abs_error": statistics.mean(native_mean_errors),
                        "topk_overlap": statistics.mean(native_agreements),
                        "raw_layer_streamed_reward_max_abs_error": max(
                            streamed_max_errors
                        ),
                        "raw_layer_streamed_reward_mean_abs_error": statistics.mean(
                            streamed_mean_errors
                        ),
                        "raw_layer_streamed_topk_overlap": statistics.mean(
                            streamed_agreements
                        ),
                        "lmcache_reward_max_abs_error": max(lmcache_max_errors),
                        "lmcache_reward_mean_abs_error": statistics.mean(
                            lmcache_mean_errors
                        ),
                        "lmcache_topk_overlap": statistics.mean(
                            lmcache_agreements
                        ),
                        "timing_samples_ms": timing_samples_ms,
                        "cuda_timing_samples_ms": cuda_timing_samples_ms,
                        "timing_summary_ms": timing_summary_ms,
                        "cuda_timing_summary_ms": cuda_timing_summary_ms,
                    }
                    records.append(record)
                    completed_cells.add(cell_key(record))
                    atomic_json(args.output, result_payload())
                    print(json.dumps(record, sort_keys=True), flush=True)
            store.clear()
            lmcache_store.clear()
            lmcache.close()
            del root_payload, store, lmcache_store, lmcache
            gc.collect()

        atomic_json(args.output, result_payload())
    finally:
        backend.model.cpu()
        del backend
        gc.collect()
        torch.cuda.empty_cache()
        synchronize()


if __name__ == "__main__":
    main()
