#!/usr/bin/env python
"""Measure SiftKV under a controlled unique-parent topology."""

from __future__ import annotations

import argparse
import gc
import json
import os
import time
from pathlib import Path
from types import SimpleNamespace

import torch

from siftkv.benchmarks.benchmark_metadata import (
    model_revision,
    sanitize_metadata,
    software_versions,
)

from siftkv.continuation_store import ContinuationStore
from siftkv.protocol import CandidateSpec
from siftkv.runtime import PreparedCandidate
from siftkv.score_ledger import ScoreLedger
from siftkv.suffix_arena import SuffixArena
from siftkv.telemetry import RuntimeTelemetry
from siftkv.token_commit import TokenDelta
from siftkv.wave_planner import CandidateWork, WavePlanner
from siftkv.worker import IncrementalPRMBackend
from siftkv.benchmarks.benchmark_metadata import validate_physical_gpu


DEFAULT_MODEL = "checkpoints/math-shepherd-mistral-7b-prm"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--history", type=int, default=128)
    parser.add_argument("--suffix", type=int, default=32)
    parser.add_argument("--siblings", type=int, default=4)
    parser.add_argument("--survivors", type=int, default=2)
    parser.add_argument("--round-two-survivors", type=int)
    parser.add_argument("--arena-pages", type=int, default=128)
    parser.add_argument("--workspace-mb", type=int, default=128)
    parser.add_argument("--disable-ancestry-coalescing", action="store_true")
    parser.add_argument("--unique-parent-control", action="store_true")
    parser.add_argument("--seed", type=int, default=19)
    parser.add_argument("--output", type=Path)
    return parser.parse_args()


def make_candidates(
    store,
    parent_handles,
    suffixes_by_parent,
    arena,
    first_candidate_id,
):
    prepared = []
    states = {}
    works = []
    candidate_id = first_candidate_id
    for parent_handle, suffixes in zip(parent_handles, suffixes_by_parent):
        parent_ids = store.materialize_tokens(parent_handle)
        reuse_len = len(parent_ids)
        for suffix in suffixes:
            marker_offset = reuse_len + len(suffix) - 1
            spec = CandidateSpec(
                candidate_id=candidate_id,
                parent_handle=parent_handle,
                trajectory_text="",
                verify_text="",
                selection_marker_count=1,
            )
            prepared_candidate = PreparedCandidate(
                spec=spec,
                child_ids=parent_ids + suffix,
                child_marker_offsets=(marker_offset,),
                token_delta=TokenDelta(
                    reuse_len=reuse_len,
                    suffix_ids=suffix,
                    new_marker_offsets=(marker_offset,),
                    rollback_marker_count=0,
                ),
                base_ledger=store.get_handle(parent_handle).ledger,
            )
            state = arena.allocate(candidate_id, len(suffix))
            prepared.append(prepared_candidate)
            states[candidate_id] = state
            works.append(CandidateWork(
                candidate_id=candidate_id,
                parent_handle=parent_handle,
                parent_path=store.path(parent_handle),
                suffix_token_count=len(suffix),
                suffix_page_count=len(state.page_ids),
            ))
            candidate_id += 1
    wave = WavePlanner(
        token_capacity=sum(work.suffix_token_count for work in works),
        page_capacity=arena.capacity_pages,
    ).plan(works)[0]
    return prepared, states, wave


def full_scores(backend, store, candidates):
    result = {}
    torch.cuda.synchronize()
    start = time.perf_counter()
    for candidate in candidates:
        parent_ids = store.materialize_tokens(candidate.spec.parent_handle)
        full_ids = parent_ids + candidate.token_delta.suffix_ids
        input_ids = torch.tensor([full_ids], dtype=torch.long, device=backend.device)
        with torch.inference_mode():
            outputs = backend._forward(input_ids, None)
        result[candidate.spec.candidate_id] = backend._marker_scores(
            outputs,
            candidate.token_delta.new_marker_offsets,
            reuse_len=0,
        )
    torch.cuda.synchronize()
    return result, time.perf_counter() - start


def streamed_scores(backend, store, wave, candidates, states):
    backend.telemetry = RuntimeTelemetry()
    torch.cuda.synchronize()
    start = time.perf_counter()
    result = backend.score_wave(store, wave, candidates, states)
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - start
    return result, elapsed, backend.telemetry.snapshot()


def compare(full, streamed, topk):
    ids = sorted(full)
    errors = [abs(full[item][0] - streamed[item][0]) for item in ids]
    full_topk = sorted(ids, key=lambda item: (-full[item][0], item))[:topk]
    streamed_topk = sorted(
        ids, key=lambda item: (-streamed[item][0], item)
    )[:topk]
    overlap = len(set(full_topk) & set(streamed_topk)) / topk
    return {
        "reward_max_abs_error": max(errors),
        "reward_mean_abs_error": sum(errors) / len(errors),
        "full_scores": {item: full[item][0] for item in ids},
        "streamed_scores": {item: streamed[item][0] for item in ids},
        "full_topk": full_topk,
        "streamed_topk": streamed_topk,
        "selection_set_agreement": set(full_topk) == set(streamed_topk),
        "ranking_order_agreement": full_topk == streamed_topk,
        "topk_overlap": overlap,
    }


def main() -> None:
    args = parse_args()
    validate_physical_gpu()
    if not 0 < args.survivors <= args.siblings:
        raise ValueError("survivors must be in [1, siblings]")
    if args.unique_parent_control and args.survivors != args.siblings:
        raise ValueError("unique-parent control must retain every round-one parent")
    round_two_survivors = args.round_two_survivors or args.survivors
    if not 0 < round_two_survivors <= args.siblings:
        raise ValueError("round-two survivors must be in [1, siblings]")

    generator = torch.Generator(device="cpu").manual_seed(args.seed)
    backend = IncrementalPRMBackend(args.model)
    backend.configure_executor(SimpleNamespace(
        executor="layer_streamed_flashinfer",
        suffix_arena_pages=args.arena_pages,
        block_size=16,
        flashinfer_workspace_mb=args.workspace_mb,
        ancestry_coalescing=not args.disable_ancestry_coalescing,
    ))
    vocab_size = int(backend.model.config.vocab_size)
    arena = SuffixArena(args.arena_pages, 16)
    store = ContinuationStore()
    records = []
    try:
        root_ids = tuple(torch.randint(
            0, vocab_size, (args.history,), generator=generator
        ).tolist())
        backend.telemetry = RuntimeTelemetry()
        root_payload = backend.root_prefill(root_ids)
        root = store.create_root(
            root_ids, ScoreLedger(), b"topology-benchmark",
            layer_payloads=root_payload,
        )

        round_one_suffixes = [[tuple(torch.randint(
            0, vocab_size, (args.suffix,), generator=generator
        ).tolist()) for _ in range(args.siblings)]]
        candidates, states, wave = make_candidates(
            store, [root.handle_id], round_one_suffixes, arena, 0
        )
        full, full_s = full_scores(backend, store, candidates)
        streamed, streamed_s, telemetry = streamed_scores(
            backend, store, wave, candidates, states
        )
        comparison = compare(full, streamed, args.survivors)
        records.append({
            "round": 1,
            "parents": 1,
            "candidates": len(candidates),
            "full_s": full_s,
            "streamed_s": streamed_s,
            **comparison,
            "telemetry": telemetry,
        })

        child_handles = []
        for candidate_id in comparison["streamed_topk"]:
            candidate = next(
                item for item in candidates if item.spec.candidate_id == candidate_id
            )
            ledger = ScoreLedger(
                candidate.token_delta.new_marker_offsets,
                streamed[candidate_id],
                1,
            )
            child = backend.commit_survivor(
                store, candidate, ledger, states[candidate_id]
            )
            child_handles.append(child.handle_id)
        records[-1]["post_commit_telemetry"] = backend.telemetry.snapshot(
            synchronize_cuda=True
        )
        for candidate in candidates:
            arena.release(candidate.spec.candidate_id)
        store.release_handle(root.handle_id)

        round_two_suffixes = [
            [tuple(torch.randint(
                0, vocab_size, (args.suffix,), generator=generator
            ).tolist()) for _ in range(1 if args.unique_parent_control else 2)]
            for _ in child_handles
        ]
        candidates, states, wave = make_candidates(
            store, child_handles, round_two_suffixes, arena, 1000
        )
        # Exercise query/KV ordering when parent siblings are interleaved.
        candidates = candidates[::2] + candidates[1::2]
        full, full_s = full_scores(backend, store, candidates)
        streamed, streamed_s, telemetry = streamed_scores(
            backend, store, wave, candidates, states
        )
        comparison = compare(
            full, streamed, min(round_two_survivors, len(candidates))
        )
        records.append({
            "round": 2,
            "parents": len(child_handles),
            "candidates": len(candidates),
            "full_s": full_s,
            "streamed_s": streamed_s,
            **comparison,
            "telemetry": telemetry,
        })
        for candidate in candidates:
            arena.release(candidate.spec.candidate_id)
        for handle_id in child_handles:
            store.release_handle(handle_id)

        payload = {
            "schema_version": 5,
            "model": backend.model_path,
            "model_revision": model_revision(backend.model_path),
            "software_versions": software_versions(),
            "executor_backend": "flashinfer",
            "vllm_attention_backend": os.environ.get("VLLM_ATTENTION_BACKEND"),
            "device": torch.cuda.get_device_name(0),
            "cuda_visible_devices": os.environ["CUDA_VISIBLE_DEVICES"],
            "source_snapshot_hash": os.environ.get("SIFTKV_SOURCE_SNAPSHOT_HASH"),
            "history": args.history,
            "suffix": args.suffix,
            "siblings": args.siblings,
            "survivors": args.survivors,
            "arena_pages": args.arena_pages,
            "workspace_mb": args.workspace_mb,
            "seed": args.seed,
            "ancestry_coalescing": not args.disable_ancestry_coalescing,
            "topology": (
                "unique_parent_per_candidate"
                if args.unique_parent_control else "multi_parent_siblings"
            ),
            "unique_parent_control": args.unique_parent_control,
            "round_two_parent_count": records[1]["parents"],
            "round_two_candidate_count": records[1]["candidates"],
            "round_two_survivors": round_two_survivors,
            "round_two_all_parents_unique": (
                records[1]["parents"] == records[1]["candidates"]
            ),
            "records": records,
        }
        payload = sanitize_metadata(payload)
        print(json.dumps(payload, indent=2))
        if args.output:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(json.dumps(payload, indent=2) + "\n")
    finally:
        store.clear()
        backend.model.cpu()
        del backend
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.synchronize()


if __name__ == "__main__":
    main()
