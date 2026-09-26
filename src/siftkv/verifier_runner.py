from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Sequence

from .continuation_store import ContinuationStore
from .prefix_stager import AncestryUnionPrefixStager, PrefixKey
from .runtime import PreparedCandidate
from .suffix_arena import SuffixState
from .telemetry import RuntimeTelemetry
from .wave_planner import VerificationWave


@dataclass(slots=True)
class ParentGroupPlan:
    prefix_key: PrefixKey
    candidates: tuple[PreparedCandidate, ...]
    row_ranges: tuple[tuple[int, int], ...]
    qo_indptr: object
    page_indptr: object
    page_indices: object
    last_page_len: object
    batch_indices: object
    positions: object
    cascade_wrapper: object


def partition_full_trie_batches(
    candidates: Sequence[PreparedCandidate], token_capacity: int
) -> list[tuple[PreparedCandidate, ...]]:
    """Partition exact scoring by full-token work without splitting a prompt."""
    if token_capacity <= 0:
        raise ValueError("full-trie token capacity must be positive")
    batches: list[tuple[PreparedCandidate, ...]] = []
    current: list[PreparedCandidate] = []
    current_tokens = 0
    for candidate in candidates:
        candidate_tokens = len(candidate.child_ids)
        if current and current_tokens + candidate_tokens > token_capacity:
            batches.append(tuple(current))
            current = []
            current_tokens = 0
        current.append(candidate)
        current_tokens += candidate_tokens
        if candidate_tokens > token_capacity:
            batches.append(tuple(current))
            current = []
            current_tokens = 0
    if current:
        batches.append(tuple(current))
    return batches


class LayerStreamedVerifierRunner:
    """Layer-streamed PRM suffix execution using FlashInfer cascade prefill."""

    def __init__(
        self,
        backend,
        *,
        capacity_pages: int,
        block_size: int,
        workspace_bytes: int = 128 * 1024 * 1024,
        ancestry_coalescing: bool = True,
        fixed_linear_rows: int | None = None,
        reference_linear_rows: int | None = None,
        direct_combined_attention: bool = False,
        paged_root_attention: bool = False,
        stream_suffix_payload: bool = True,
        capture_full_trie_payload: bool = True,
        trie_payload_min_candidates: int = 64,
        continuation_payload_budget_bytes: int | None = None,
        full_trie_token_capacity: int | None = None,
        exact_score_batch_tokens: int | None = None,
    ) -> None:
        import flashinfer

        self.flashinfer = flashinfer
        self.backend = backend
        self.torch = backend.torch
        self.device = backend.device
        self.model = backend.model
        self.base_model = backend.base_model
        self.config = self.base_model.config
        self.layers = self.base_model.layers
        self.vllm_layers = backend.framework == "vllm"
        self.num_layers = int(self.config.num_hidden_layers)
        self.num_qo_heads = int(self.config.num_attention_heads)
        self.num_kv_heads = int(self.config.num_key_value_heads)
        self.head_dim = int(self.config.hidden_size // self.num_qo_heads)
        self.block_size = block_size
        self.capacity_pages = capacity_pages
        self.dtype = next(self.model.parameters()).dtype
        self.ancestry_coalescing = ancestry_coalescing
        self.fixed_linear_rows = fixed_linear_rows
        self.reference_linear_rows = reference_linear_rows
        self.direct_combined_attention = direct_combined_attention
        self.paged_root_attention = paged_root_attention
        self.stream_suffix_payload = stream_suffix_payload
        self.capture_full_trie_payload = capture_full_trie_payload
        self.trie_payload_min_candidates = trie_payload_min_candidates
        self.continuation_payload_budget_bytes = (
            continuation_payload_budget_bytes
        )
        self.full_trie_token_capacity = full_trie_token_capacity
        self.exact_score_batch_tokens = exact_score_batch_tokens
        self._capture_full_trie_payload = False
        self.deduplicate_full_trie_linear = ancestry_coalescing
        if fixed_linear_rows is not None and reference_linear_rows is not None:
            raise ValueError(
                "fixed and reference-shape linear execution are mutually exclusive"
            )
        self.reference_linear_workspace = None
        if reference_linear_rows is not None:
            from .reference_linear import REFERENCE_WORKSPACE_BYTES

            self.reference_linear_workspace = self.torch.empty(
                REFERENCE_WORKSPACE_BYTES,
                dtype=self.torch.uint8,
                device=self.device,
            )
        self.workspace = self.torch.empty(
            workspace_bytes, dtype=self.torch.uint8, device=self.device
        )
        cache_layer_count = 1 if self.stream_suffix_payload else self.num_layers
        self.suffix_cache = [
            self.torch.empty(
                (
                    capacity_pages,
                    2,
                    block_size,
                    self.num_kv_heads,
                    self.head_dim,
                ),
                dtype=self.dtype,
                device=self.device,
            )
            for _ in range(cache_layer_count)
        ]
        self.compute_stream = self.torch.cuda.Stream(device=self.device)
        self.prefix_stager = AncestryUnionPrefixStager(
            self.torch,
            self.device,
            None,
            coalesce=self.ancestry_coalescing,
        )
        self._commit_pack_keys = None
        self._commit_pack_values = None
        self._stream_d2h_slots = None
        self._full_trie_payload_records = {}
        if self.stream_suffix_payload:
            self._stream_d2h_slots = self.torch.empty(
                (
                    2,
                    2,
                    capacity_pages * block_size,
                    self.num_kv_heads,
                    self.head_dim,
                ),
                dtype=self.dtype,
                device="cpu",
                pin_memory=True,
            )
        if not self.stream_suffix_payload:
            self._commit_pack_keys = self.torch.empty(
                (
                    capacity_pages,
                    block_size,
                    self.num_kv_heads,
                    self.head_dim,
                ),
                dtype=self.dtype,
                device=self.device,
            )
            self._commit_pack_values = self.torch.empty_like(
                self._commit_pack_keys
            )
        self._inv_freq = None
        if not self.vllm_layers:
            self._inv_freq = 1.0 / (
                float(getattr(self.config, "rope_theta", 10000.0))
                ** (
                    self.torch.arange(
                        0,
                        self.head_dim,
                        2,
                        dtype=self.torch.float32,
                        device=self.device,
                    )
                    / self.head_dim
                )
            )

    @property
    def allocated_bytes(self) -> int:
        return (
            sum(
                tensor.numel() * tensor.element_size()
                for tensor in self.suffix_cache
            )
            + sum(
                tensor.numel() * tensor.element_size()
                for tensor in (self._commit_pack_keys, self._commit_pack_values)
                if tensor is not None
            )
            + self.workspace.numel() * self.workspace.element_size()
            + (
                self.reference_linear_workspace.numel()
                if self.reference_linear_workspace is not None
                else 0
            )
        )

    def prefill_root(
        self,
        token_ids: Sequence[int],
        telemetry: RuntimeTelemetry | None,
    ) -> Mapping[int, tuple[object, object]]:
        """Build root KV with the same FlashInfer math used for suffixes."""
        torch = self.torch
        ids = torch.tensor(token_ids, dtype=torch.long, device=self.device)
        positions = torch.arange(len(token_ids), dtype=torch.long, device=self.device)
        host_payload = {}
        transferred = 0
        root_attention = None
        if self.paged_root_attention:
            page_count = (len(token_ids) + self.block_size - 1) // self.block_size
            qo_indptr = torch.tensor(
                [0, len(token_ids)], dtype=torch.int32, device=self.device
            )
            page_indptr = torch.tensor(
                [0, page_count], dtype=torch.int32, device=self.device
            )
            page_indices = torch.arange(
                page_count, dtype=torch.int32, device=self.device
            )
            last_page_len = torch.tensor(
                [len(token_ids) % self.block_size or self.block_size],
                dtype=torch.int32,
                device=self.device,
            )
            sequence_lengths = torch.tensor(
                [len(token_ids)], dtype=torch.int32, device=self.device
            )
            batch_indices, append_positions = (
                self.flashinfer.get_batch_indices_positions(
                    qo_indptr, sequence_lengths, len(token_ids)
                )
            )
            root_cache = torch.empty(
                (
                    page_count,
                    2,
                    self.block_size,
                    self.num_kv_heads,
                    self.head_dim,
                ),
                dtype=self.dtype,
                device=self.device,
            )
            root_attention = self.flashinfer.BatchPrefillWithPagedKVCacheWrapper(
                self.workspace, "NHD"
            )
            root_attention.plan(
                qo_indptr,
                page_indptr,
                page_indices,
                last_page_len,
                self.num_qo_heads,
                self.num_kv_heads,
                self.head_dim,
                self.block_size,
                causal=True,
                sm_scale=self.head_dim ** -0.5,
                q_data_type=self.dtype,
                kv_data_type=self.dtype,
            )
        with torch.inference_mode():
            hidden = self.base_model.embed_tokens(ids)
            layer_residual = None
            for layer_id, layer in enumerate(self.layers):
                normed, layer_residual = self._input_norm(
                    layer, hidden, layer_residual
                )
                attn = layer.self_attn
                q, k, v = self._project_qkv(attn, normed, positions)

                key_host = torch.empty(
                    (1, self.num_kv_heads, len(token_ids), self.head_dim),
                    dtype=self.dtype,
                    device="cpu",
                    pin_memory=True,
                )
                value_host = torch.empty_like(key_host, pin_memory=True)
                key_host[0].copy_(k.transpose(0, 1), non_blocking=True)
                value_host[0].copy_(v.transpose(0, 1), non_blocking=True)
                host_payload[layer_id] = (key_host, value_host)
                transferred += (
                    key_host.numel() + value_host.numel()
                ) * key_host.element_size()

                if root_attention is None:
                    attn_output = self.flashinfer.single_prefill_with_kv_cache(
                        q,
                        k,
                        v,
                        causal=True,
                        kv_layout="NHD",
                        sm_scale=self.head_dim ** -0.5,
                    )
                else:
                    self.flashinfer.append_paged_kv_cache(
                        k,
                        v,
                        batch_indices,
                        append_positions,
                        root_cache,
                        page_indices,
                        page_indptr,
                        last_page_len,
                        kv_layout="NHD",
                    )
                    attn_output = root_attention.run(q, root_cache)
                hidden, layer_residual = self._finish_layer(
                    layer, attn_output, layer_residual
                )

        torch.cuda.current_stream(self.device).synchronize()
        if telemetry is not None:
            telemetry.add("d2h_bytes", transferred)
            telemetry.add("root_tokens_processed", len(token_ids))
        return host_payload

    def score_wave(
        self,
        store: ContinuationStore,
        wave: VerificationWave,
        candidates: Sequence[PreparedCandidate],
        suffix_states: Mapping[int, SuffixState],
        telemetry: RuntimeTelemetry | None,
    ) -> Mapping[int, Sequence[float]]:
        nonempty = [candidate for candidate in candidates if candidate.token_delta.suffix_ids]
        for candidate in candidates:
            suffix_states[candidate.spec.candidate_id].payload = {}
        if not nonempty:
            return {candidate.spec.candidate_id: () for candidate in candidates}

        stager = self.prefix_stager
        stager.telemetry = telemetry
        anchor = self.torch.cuda.Event(enable_timing=True)
        anchor.record(self.torch.cuda.current_stream(self.device))
        self.compute_stream.wait_event(anchor)
        for state in suffix_states.values():
            for event in state.prior_page_events:
                self.compute_stream.wait_event(event)
        layer_intervals = []
        staged_layers = []
        streamed_host_slab = None
        streamed_started = None
        streamed_finished = None
        d2h_stream = None
        streamed_pending = {}
        with self.torch.inference_mode(), self.torch.cuda.stream(self.compute_stream):
            wave_started = self.torch.cuda.Event(enable_timing=True)
            wave_started.record(self.compute_stream)
            (
                plans,
                flat_candidates,
                token_ids,
                position_tensor,
            ) = self._build_plans(nonempty, suffix_states)
            prefix_keys = tuple(dict.fromkeys(plan.prefix_key for plan in plans))
            hidden = self.base_model.embed_tokens(token_ids)
            layer_residual = None

            if self.stream_suffix_payload:
                d2h_stream = self.backend.d2h_stream
                streamed_host_slab = self.torch.empty(
                    (
                        self.num_layers,
                        2,
                        len(token_ids),
                        self.num_kv_heads,
                        self.head_dim,
                    ),
                    dtype=self.dtype,
                    device="cpu",
                )
                token_start = 0
                for candidate in flat_candidates:
                    candidate_id = candidate.spec.candidate_id
                    token_end = token_start + len(
                        candidate.token_delta.suffix_ids
                    )
                    suffix_states[candidate_id].payload = {
                        layer_id: (
                            streamed_host_slab[
                                layer_id, 0, token_start:token_end
                            ].transpose(0, 1).unsqueeze(0),
                            streamed_host_slab[
                                layer_id, 1, token_start:token_end
                            ].transpose(0, 1).unsqueeze(0),
                        )
                        for layer_id in range(self.num_layers)
                    }
                    token_start = token_end
                with self.torch.cuda.stream(d2h_stream):
                    d2h_stream.wait_event(wave_started)
                    streamed_started = self.torch.cuda.Event(
                        enable_timing=True
                    )
                    streamed_started.record(d2h_stream)

        staged = stager.stage_layer_async(
            store, 0, prefix_keys, after_event=anchor
        )
        staged_layers.append(staged)
        with self.torch.inference_mode(), self.torch.cuda.stream(self.compute_stream):
            for layer_id, layer in enumerate(self.layers):
                self.compute_stream.wait_event(staged.ready_event)
                layer_started = self.torch.cuda.Event(enable_timing=True)
                layer_started.record(self.compute_stream)
                staged.record_stream(self.compute_stream)
                next_staged = None
                if layer_id + 1 < self.num_layers:
                    next_staged = stager.stage_layer_async(
                        store, layer_id + 1, prefix_keys
                    )
                    staged_layers.append(next_staged)

                normed, layer_residual = self._input_norm(
                    layer, hidden, layer_residual
                )
                attn = layer.self_attn
                q, k, v = self._project_qkv(attn, normed, position_tensor)

                if self.stream_suffix_payload:
                    slot_id = layer_id % len(self._stream_d2h_slots)
                    pending = streamed_pending.pop(slot_id, None)
                    if pending is not None:
                        pending_layer, pending_event = pending
                        pending_event.synchronize()
                        streamed_host_slab[pending_layer].copy_(
                            self._stream_d2h_slots[
                                slot_id, :, : len(token_ids)
                            ]
                        )
                    kv_ready = self.torch.cuda.Event()
                    kv_ready.record(self.compute_stream)
                    with self.torch.cuda.stream(d2h_stream):
                        d2h_stream.wait_event(kv_ready)
                        self._stream_d2h_slots[
                            slot_id, 0, : len(token_ids)
                        ].copy_(
                            k, non_blocking=True
                        )
                        self._stream_d2h_slots[
                            slot_id, 1, : len(token_ids)
                        ].copy_(
                            v, non_blocking=True
                        )
                        copied = self.torch.cuda.Event()
                        copied.record(d2h_stream)
                    streamed_pending[slot_id] = (layer_id, copied)
                    k.record_stream(d2h_stream)
                    v.record_stream(d2h_stream)

                layer_cache = self.suffix_cache[
                    0 if self.stream_suffix_payload else layer_id
                ]
                attn_output = self.torch.empty_like(q)
                for plan in plans:
                    group_k = self._gather_rows(k, plan.row_ranges)
                    group_v = self._gather_rows(v, plan.row_ranges)
                    self.flashinfer.append_paged_kv_cache(
                        group_k,
                        group_v,
                        plan.batch_indices,
                        plan.positions,
                        layer_cache,
                        plan.page_indices,
                        plan.page_indptr,
                        plan.last_page_len,
                        kv_layout="NHD",
                    )
                    prefix_k, prefix_v = staged.prefixes[plan.prefix_key]
                    if self.direct_combined_attention:
                        for row_range in plan.row_ranges:
                            start, end = row_range
                            combined_k = self.torch.cat(
                                (prefix_k, k[start:end]), dim=0
                            )
                            combined_v = self.torch.cat(
                                (prefix_v, v[start:end]), dim=0
                            )
                            candidate_output = (
                                self.flashinfer.single_prefill_with_kv_cache(
                                    q[start:end],
                                    combined_k,
                                    combined_v,
                                    causal=True,
                                    kv_layout="NHD",
                                    sm_scale=self.head_dim ** -0.5,
                                )
                            )
                            attn_output[start:end].copy_(candidate_output)
                    else:
                        group_q = self._gather_rows(q, plan.row_ranges)
                        prefix_output, prefix_lse = (
                            self.flashinfer.single_prefill_with_kv_cache(
                                group_q,
                                prefix_k,
                                prefix_v,
                                causal=False,
                                kv_layout="NHD",
                                sm_scale=self.head_dim ** -0.5,
                                return_lse=True,
                            )
                        )
                        suffix_output, suffix_lse = plan.cascade_wrapper.run(
                            group_q,
                            layer_cache,
                            return_lse=True,
                        )
                        self.flashinfer.merge_state_in_place(
                            prefix_output,
                            prefix_lse,
                            suffix_output,
                            suffix_lse,
                        )
                        self._scatter_rows(
                            attn_output, plan.row_ranges, prefix_output
                        )

                hidden, layer_residual = self._finish_layer(
                    layer, attn_output, layer_residual
                )
                if telemetry is not None:
                    telemetry.add("layer_streamed_tokens", hidden.shape[0])
                layer_finished = self.torch.cuda.Event(enable_timing=True)
                layer_finished.record(self.compute_stream)
                layer_intervals.append((layer_started, layer_finished))
                staged = next_staged

            hidden = self._final_norm(hidden, layer_residual)
            scores = self._score_markers(flat_candidates, hidden)
            done = self.torch.cuda.Event(enable_timing=True)
            done.record(self.compute_stream)

        if self.stream_suffix_payload:
            with self.torch.cuda.stream(d2h_stream):
                streamed_finished = self.torch.cuda.Event(enable_timing=True)
                streamed_finished.record(d2h_stream)
            with self.torch.inference_mode():
                for slot_id, (layer_id, copied) in streamed_pending.items():
                    copied.synchronize()
                    streamed_host_slab[layer_id].copy_(
                        self._stream_d2h_slots[slot_id, :, : len(token_ids)]
                    )
            streamed_finished.synchronize()

        for candidate in nonempty:
            state = suffix_states[candidate.spec.candidate_id]
            state.ready_event = (
                done
            )
            if self.stream_suffix_payload:
                state.release_event = done

        self.torch.cuda.current_stream(self.device).wait_event(done)
        if telemetry is not None:
            telemetry.add("linear_tokens_processed", len(token_ids))
            telemetry.add("flashinfer_parent_groups", len(plans))
            if streamed_host_slab is not None:
                transferred = (
                    streamed_host_slab.numel()
                    * streamed_host_slab.element_size()
                )
                telemetry.add("d2h_bytes", transferred)
                telemetry.add("streamed_suffix_d2h_bytes", transferred)
                telemetry.add_cuda_interval(
                    "d2h_cuda", streamed_started, streamed_finished
                )
            telemetry.observe_peak("executor_allocated_bytes", self.allocated_bytes)
            telemetry.observe_peak(
                "hbm_allocated_bytes",
                self.torch.cuda.max_memory_allocated(self.device),
            )
            telemetry.observe_peak(
                "hbm_reserved_bytes",
                self.torch.cuda.max_memory_reserved(self.device),
            )
            h2d_ms = sum(
                item.started_event.elapsed_time(item.ready_event)
                for item in staged_layers
            )
            compute_ms = sum(
                started.elapsed_time(finished)
                for started, finished in layer_intervals
            )
            overlap_ms = self._interval_overlap_ms(
                anchor,
                [
                    (item.started_event, item.ready_event)
                    for item in staged_layers
                ],
                layer_intervals,
            )
            telemetry.add_duration("h2d_cuda", h2d_ms / 1000.0)
            telemetry.add_duration("layer_compute_cuda", compute_ms / 1000.0)
            telemetry.add_duration(
                "h2d_compute_overlap", overlap_ms / 1000.0
            )
            telemetry.add_duration(
                "executor_cuda", wave_started.elapsed_time(done) / 1000.0
            )
        for candidate in candidates:
            scores.setdefault(candidate.spec.candidate_id, ())
        return scores

    def score_full_trie(
        self,
        candidates: Sequence[PreparedCandidate],
        telemetry: RuntimeTelemetry | None = None,
    ) -> Mapping[int, Sequence[float]]:
        if not candidates:
            return {}
        self._full_trie_payload_records = {}
        projected_payload_bytes = (
            sum(len(candidate.child_ids) for candidate in candidates)
            * self.num_layers
            * 2
            * self.num_kv_heads
            * self.head_dim
            * self.dtype.itemsize
        )
        within_payload_budget = (
            self.continuation_payload_budget_bytes is None
            or projected_payload_bytes
            <= self.continuation_payload_budget_bytes
        )
        self._capture_full_trie_payload = (
            self.stream_suffix_payload
            and self.capture_full_trie_payload
            and len(candidates) >= self.trie_payload_min_candidates
            and within_payload_budget
        )
        if telemetry is not None:
            telemetry.observe_peak(
                "projected_full_trie_payload_bytes", projected_payload_bytes
            )
            if not within_payload_budget:
                telemetry.add("full_trie_payload_budget_skips", 1)
        scheduler_config = self.backend.vllm_runtime.llm_engine.scheduler_config
        native_token_capacity = int(scheduler_config.max_num_batched_tokens)
        for candidate in candidates:
            if len(candidate.child_ids) > native_token_capacity:
                raise ValueError(
                    "full-trie candidate exceeds native scheduler token capacity"
                )
        requested_token_capacity = (
            self.full_trie_token_capacity
            if not self.ancestry_coalescing
            and self.full_trie_token_capacity is not None
            else native_token_capacity
        )
        if self.exact_score_batch_tokens is not None:
            requested_token_capacity = min(
                requested_token_capacity, self.exact_score_batch_tokens
            )
        token_capacity = min(native_token_capacity, requested_token_capacity)
        batches = partition_full_trie_batches(candidates, token_capacity)

        scores = {}
        started = None
        if telemetry is not None:
            started = self.torch.cuda.Event(enable_timing=True)
            started.record(self.torch.cuda.current_stream(self.device))
        try:
            for batch in batches:
                batch_tokens = sum(len(candidate.child_ids) for candidate in batch)
                if (
                    not self.ancestry_coalescing
                    and batch_tokens > token_capacity
                ):
                    # A single prompt can be larger than the custom trie batch
                    # target. Native vLLM scoring preserves exact semantics and
                    # lets its scheduler handle the indivisible request safely.
                    scores.update(self.backend.refine_boundary(batch))
                    if telemetry is not None:
                        telemetry.add(
                            "trie_native_oversized_fallback_batches", 1
                        )
                        telemetry.add(
                            "trie_native_oversized_fallback_candidates", len(batch)
                        )
                        telemetry.add(
                            "trie_native_oversized_fallback_tokens", batch_tokens
                        )
                else:
                    batch_scores = self._score_full_trie_batch_resilient(
                        batch, telemetry
                    )
                    scores.update(batch_scores)
            if telemetry is not None:
                finished = self.torch.cuda.Event(enable_timing=True)
                finished.record(self.torch.cuda.current_stream(self.device))
                finished.synchronize()
                telemetry.add_duration(
                    "trie_cuda", started.elapsed_time(finished) / 1000.0
                )
                telemetry.observe_peak("trie_token_capacity", token_capacity)
                telemetry.add("trie_native_batches", len(batches))
                telemetry.add(
                    "trie_requested_token_capacity", requested_token_capacity
                )
                telemetry.add(
                    "trie_effective_token_capacity", token_capacity
                )
                telemetry.add(
                    "trie_oversized_target_batches",
                    sum(
                        sum(len(candidate.child_ids) for candidate in batch)
                        > token_capacity
                        for batch in batches
                    ),
                )
            return scores
        finally:
            if telemetry is not None:
                telemetry.observe_peak(
                    "trie_reserved_bytes",
                    self.torch.cuda.memory_reserved(self.device),
                )

    def _score_full_trie_batch_resilient(
        self,
        candidates: Sequence[PreparedCandidate],
        telemetry: RuntimeTelemetry | None,
    ) -> Mapping[int, Sequence[float]]:
        """Retry an exact batch at smaller semantically equivalent shapes."""
        try:
            return self._score_full_trie_batch(candidates, telemetry)
        except self.torch.OutOfMemoryError:
            candidate_ids = {
                candidate.spec.candidate_id for candidate in candidates
            }
            for candidate_id in candidate_ids:
                self._full_trie_payload_records.pop(candidate_id, None)
            self.torch.cuda.empty_cache()
            if telemetry is not None:
                telemetry.add("trie_oom_replans", 1)
                telemetry.add("trie_oom_replanned_candidates", len(candidates))
                telemetry.add(
                    "trie_oom_replanned_tokens",
                    sum(len(candidate.child_ids) for candidate in candidates),
                )
            if len(candidates) == 1:
                if telemetry is not None:
                    telemetry.add("trie_native_oom_fallbacks", 1)
                return self.backend.refine_boundary(candidates)
            midpoint = len(candidates) // 2
            scores = dict(self._score_full_trie_batch_resilient(
                candidates[:midpoint], telemetry
            ))
            scores.update(self._score_full_trie_batch_resilient(
                candidates[midpoint:], telemetry
            ))
            return scores

    def _score_full_trie_batch(
        self,
        candidates: Sequence[PreparedCandidate],
        telemetry: RuntimeTelemetry | None = None,
    ) -> Mapping[int, Sequence[float]]:
        """Score full prompts while projecting each unique trie token once."""
        if not candidates:
            return {}
        if not self.vllm_layers:
            raise RuntimeError("full-trie scoring requires vLLM model layers")
        torch = self.torch
        edges: dict[tuple[int, int], int] = {}
        node_token_ids: list[int] = []
        node_positions: list[int] = []
        candidate_nodes: list[list[int]] = []
        candidate_new_node_counts: list[int] = []
        for candidate in candidates:
            parent_node = -1
            path = []
            new_node_count = 0
            for position, token_id in enumerate(candidate.child_ids):
                key = (parent_node, token_id)
                node_id = edges.get(key)
                if node_id is None:
                    node_id = len(node_token_ids)
                    edges[key] = node_id
                    node_token_ids.append(token_id)
                    node_positions.append(position)
                    new_node_count += 1
                path.append(node_id)
                parent_node = node_id
            candidate_nodes.append(path)
            candidate_new_node_counts.append(new_node_count)

        lengths = [len(path) for path in candidate_nodes]
        expanded_node_ids = [
            node_id for path in candidate_nodes for node_id in path
        ]
        expanded_rows = len(expanded_node_ids)
        unique_rows = len(node_token_ids)
        first_occurrence = [0] * unique_rows
        seen = set()
        for row, node_id in enumerate(expanded_node_ids):
            if node_id not in seen:
                first_occurrence[node_id] = row
                seen.add(node_id)

        qo = [0]
        for length in lengths:
            qo.append(qo[-1] + length)
        qo_tensor = torch.tensor(qo, dtype=torch.int32, device=self.device)
        attention_candidate_indices = [
            index
            for index, count in enumerate(candidate_new_node_counts)
            if count
        ]
        attention_q_lengths = [
            candidate_new_node_counts[index]
            for index in attention_candidate_indices
        ]
        attention_kv_lengths = [
            lengths[index] for index in attention_candidate_indices
        ]
        attention_qo = [0]
        attention_kv_indptr = [0]
        attention_expanded_rows = []
        for index, q_length, kv_length in zip(
            attention_candidate_indices,
            attention_q_lengths,
            attention_kv_lengths,
        ):
            attention_qo.append(attention_qo[-1] + q_length)
            attention_kv_indptr.append(attention_kv_indptr[-1] + kv_length)
            attention_expanded_rows.extend(range(qo[index], qo[index + 1]))
        if attention_qo[-1] != unique_rows:
            raise RuntimeError("trie query compaction lost unique nodes")
        attention_qo_tensor = torch.tensor(
            attention_qo, dtype=torch.int32, device=self.device
        )
        attention_kv_indptr_tensor = torch.tensor(
            attention_kv_indptr, dtype=torch.int32, device=self.device
        )
        attention_row_index = torch.tensor(
            attention_expanded_rows, dtype=torch.long, device=self.device
        )
        attention_node_index = torch.tensor(
            [expanded_node_ids[row] for row in attention_expanded_rows],
            dtype=torch.long,
            device=self.device,
        )
        expanded_index = torch.tensor(
            expanded_node_ids, dtype=torch.long, device=self.device
        )
        first_index = torch.tensor(
            first_occurrence, dtype=torch.long, device=self.device
        )
        positions = torch.tensor(
            node_positions, dtype=torch.long, device=self.device
        )
        token_ids = torch.tensor(
            node_token_ids, dtype=torch.long, device=self.device
        )
        trie_host_slab = None
        trie_pending = {}
        trie_d2h_stream = None
        if self._capture_full_trie_payload:
            trie_host_slab = torch.empty(
                (
                    self.num_layers,
                    2,
                    unique_rows,
                    self.num_kv_heads,
                    self.head_dim,
                ),
                dtype=self.dtype,
                device="cpu",
            )
            trie_d2h_stream = self.backend.d2h_stream
        expanded_positions = positions.index_select(0, expanded_index)
        expanded_token_ids = token_ids.index_select(0, expanded_index)
        diagnostic_native = getattr(
            self, "diagnostic_native_first_batch", None
        )

        def compare_native(name, value):
            if diagnostic_native is None or telemetry is None:
                return
            reference = diagnostic_native[name]
            if value.shape != reference.shape:
                raise RuntimeError(
                    f"native/trie diagnostic shape mismatch for {name}: "
                    f"{tuple(value.shape)} != {tuple(reference.shape)}"
                )
            error = (value.float() - reference.float()).abs()
            telemetry.add(
                f"trie_oracle_{name}_mismatches",
                int(torch.count_nonzero(error).item()),
            )
            telemetry.observe_peak(
                f"trie_oracle_{name}_abs_error",
                float(error.max().item()),
            )

        from .reference_linear import REFERENCE_WORKSPACE_BYTES
        from vllm.vllm_flash_attn import flash_attn_varlen_func

        if self.reference_linear_workspace is None:
            self.reference_linear_workspace = torch.empty(
                REFERENCE_WORKSPACE_BYTES,
                dtype=torch.uint8,
                device=self.device,
            )
        previous_reference_rows = self.reference_linear_rows
        self.reference_linear_rows = expanded_rows
        try:
            with torch.inference_mode():
                hidden = self.base_model.embed_tokens(
                    token_ids
                    if self.deduplicate_full_trie_linear
                    else expanded_token_ids
                )
                if diagnostic_native is not None and telemetry is not None:
                    telemetry.add(
                        "trie_oracle_position_mismatches",
                        int(torch.count_nonzero(
                            expanded_positions
                            != diagnostic_native["positions"]
                        ).item()),
                    )
                compare_native(
                    "layer_input",
                    hidden.index_select(0, expanded_index)
                    if self.deduplicate_full_trie_linear
                    else hidden,
                )
                residual = None
                for layer_index, layer in enumerate(self.layers):
                    normed, residual = self._input_norm(layer, hidden, residual)
                    attn = layer.self_attn
                    if self.deduplicate_full_trie_linear:
                        qkv = self._apply_linear(attn.qkv_proj, normed)
                    else:
                        qkv = attn.qkv_proj(normed)
                        if isinstance(qkv, tuple):
                            qkv = qkv[0]
                    q, k, v = qkv.split(
                        [attn.q_size, attn.kv_size, attn.kv_size], dim=-1
                    )
                    if self.deduplicate_full_trie_linear:
                        q, k = attn.rotary_emb(positions, q, k)
                        unique_q = q.view(
                            -1, self.num_qo_heads, self.head_dim
                        )
                        unique_k = k.view(
                            -1, self.num_kv_heads, self.head_dim
                        )
                        unique_v = v.view(
                            -1, self.num_kv_heads, self.head_dim
                        )
                        if trie_host_slab is not None:
                            slot_id = layer_index % len(self._stream_d2h_slots)
                            pending = trie_pending.pop(slot_id, None)
                            if pending is not None:
                                pending_layer, pending_event = pending
                                pending_event.synchronize()
                                trie_host_slab[pending_layer].copy_(
                                    self._stream_d2h_slots[
                                        slot_id, :, :unique_rows
                                    ]
                                )
                            kv_ready = torch.cuda.Event()
                            kv_ready.record(torch.cuda.current_stream(self.device))
                            with torch.cuda.stream(trie_d2h_stream):
                                trie_d2h_stream.wait_event(kv_ready)
                                self._stream_d2h_slots[
                                    slot_id, 0, :unique_rows
                                ].copy_(unique_k, non_blocking=True)
                                self._stream_d2h_slots[
                                    slot_id, 1, :unique_rows
                                ].copy_(unique_v, non_blocking=True)
                                copied = torch.cuda.Event()
                                copied.record(trie_d2h_stream)
                            trie_pending[slot_id] = (layer_index, copied)
                            unique_k.record_stream(trie_d2h_stream)
                            unique_v.record_stream(trie_d2h_stream)
                        attention_k = unique_k.index_select(
                            0, attention_node_index
                        )
                        attention_v = unique_v.index_select(
                            0, attention_node_index
                        )
                    else:
                        expanded_q, expanded_k, expanded_v = q, k, v
                        expanded_q, expanded_k = attn.rotary_emb(
                            expanded_positions, expanded_q, expanded_k
                        )
                        expanded_q = expanded_q.view(
                            -1, self.num_qo_heads, self.head_dim
                        )
                        expanded_k = expanded_k.view(
                            -1, self.num_kv_heads, self.head_dim
                        )
                        expanded_v = expanded_v.view(
                            -1, self.num_kv_heads, self.head_dim
                        )
                        unique_q = expanded_q.index_select(0, first_index)
                        attention_k = expanded_k.index_select(
                            0, attention_row_index
                        )
                        attention_v = expanded_v.index_select(
                            0, attention_row_index
                        )
                    if self.deduplicate_full_trie_linear:
                        unique_attention = flash_attn_varlen_func(
                            q=unique_q,
                            k=attention_k,
                            v=attention_v,
                            cu_seqlens_q=attention_qo_tensor,
                            cu_seqlens_k=attention_kv_indptr_tensor,
                            max_seqlen_q=max(attention_q_lengths),
                            max_seqlen_k=max(attention_kv_lengths),
                            softmax_scale=self.head_dim ** -0.5,
                            causal=True,
                            window_size=(-1, -1),
                            alibi_slopes=None,
                        )
                    else:
                        expanded_output = flash_attn_varlen_func(
                            q=expanded_q,
                            k=expanded_k,
                            v=expanded_v,
                            cu_seqlens_q=qo_tensor,
                            cu_seqlens_k=qo_tensor,
                            max_seqlen_q=max(lengths),
                            max_seqlen_k=max(lengths),
                            softmax_scale=self.head_dim ** -0.5,
                            causal=True,
                            window_size=(-1, -1),
                            alibi_slopes=None,
                        )
                    if (
                        diagnostic_native is not None
                        and telemetry is not None
                        and layer_index == 0
                        and self.deduplicate_full_trie_linear
                    ):
                        expanded_q = unique_q.index_select(
                            0, expanded_index
                        )
                        expanded_k = unique_k.index_select(
                            0, expanded_index
                        )
                        expanded_v = unique_v.index_select(
                            0, expanded_index
                        )
                        expanded_output = flash_attn_varlen_func(
                            q=expanded_q,
                            k=expanded_k,
                            v=expanded_v,
                            cu_seqlens_q=qo_tensor,
                            cu_seqlens_k=qo_tensor,
                            max_seqlen_q=max(lengths),
                            max_seqlen_k=max(lengths),
                            softmax_scale=self.head_dim ** -0.5,
                            causal=True,
                            window_size=(-1, -1),
                            alibi_slopes=None,
                        )
                        collapsed_expanded = unique_attention.index_select(
                            0, expanded_index
                        )
                        attention_error = (
                            expanded_output.float()
                            - collapsed_expanded.float()
                        ).abs()
                        telemetry.add(
                            "trie_layer0_duplicate_attention_mismatches",
                            int(torch.count_nonzero(attention_error).item()),
                        )
                        telemetry.observe_peak(
                            "trie_layer0_duplicate_attention_abs_error",
                            float(attention_error.max().item()),
                        )
                    if self.deduplicate_full_trie_linear:
                        unique_attention = unique_attention.reshape(
                            -1, self.config.hidden_size
                        )
                        hidden = self._apply_linear(
                            attn.o_proj, unique_attention
                        )
                    else:
                        hidden = attn.o_proj(
                            expanded_output.reshape(
                                -1, self.config.hidden_size
                            )
                        )
                        if isinstance(hidden, tuple):
                            hidden = hidden[0]
                    hidden, residual = layer.post_attention_layernorm(
                        hidden, residual
                    )
                    if self.deduplicate_full_trie_linear:
                        unique_gate_up = self._apply_linear(
                            layer.mlp.gate_up_proj, hidden
                        )
                        unique_activated = layer.mlp.act_fn(unique_gate_up)
                    else:
                        gate_up = layer.mlp.gate_up_proj(hidden)
                        if isinstance(gate_up, tuple):
                            gate_up = gate_up[0]
                        activated = layer.mlp.act_fn(gate_up)
                    if self.deduplicate_full_trie_linear:
                        hidden = self._apply_linear(
                            layer.mlp.down_proj, unique_activated
                        )
                    else:
                        hidden = layer.mlp.down_proj(activated)
                        if isinstance(hidden, tuple):
                            hidden = hidden[0]
                    if layer_index == 0 and diagnostic_native is not None:
                        compare_native(
                            "layer_output_hidden",
                            hidden.index_select(0, expanded_index)
                            if self.deduplicate_full_trie_linear
                            else hidden,
                        )
                        compare_native(
                            "layer_output_residual",
                            residual.index_select(0, expanded_index)
                            if self.deduplicate_full_trie_linear
                            else residual,
                        )
                hidden = self._final_norm(hidden, residual)
                compare_native(
                    "model_output",
                    hidden.index_select(0, expanded_index)
                    if self.deduplicate_full_trie_linear
                    else hidden,
                )

                marker_rows_by_candidate = []
                marker_counts = []
                for candidate_index, candidate in enumerate(candidates):
                    if (
                        self.deduplicate_full_trie_linear
                        and self.backend.kind != "skywork"
                    ):
                        rows = [
                            candidate_nodes[candidate_index][offset]
                            for offset in candidate.child_marker_offsets
                        ]
                    else:
                        rows = [
                            qo[candidate_index] + offset
                            for offset in candidate.child_marker_offsets
                        ]
                    marker_rows_by_candidate.append(rows)
                    marker_counts.append(len(rows))
                flat_scores = []
                skywork_logits = None
                if self.backend.kind == "skywork":
                    # Skywork applies its reward head to every flattened
                    # scheduler row before ALL pooling. Preserve that exact
                    # execution shape, including any bias/dropout/activation,
                    # and only then select marker rows.
                    score_input = (
                        hidden.index_select(0, expanded_index)
                        if self.deduplicate_full_trie_linear
                        else hidden
                    )
                    compare_native("marker_input", score_input)
                    if hasattr(self.model, "v_head"):
                        skywork_logits = self.model.v_head(score_input)
                        compare_native("score_linear_output", skywork_logits)
                    elif hasattr(self.model, "score"):
                        score_head = self.model.score
                        if len(score_head) != 3:
                            raise RuntimeError(
                                "Skywork reward head must be Linear-ReLU-Linear"
                            )
                        score_hidden = self._apply_linear(
                            score_head[0], score_input
                        )
                        compare_native("score_linear_0_output", score_hidden)
                        score_activated = score_head[1](score_hidden)
                        compare_native("score_relu_output", score_activated)
                        skywork_logits = self._apply_linear(
                            score_head[2], score_activated
                        )
                    else:
                        raise RuntimeError("Skywork model has no reward head")
                    if isinstance(skywork_logits, tuple):
                        skywork_logits = skywork_logits[0]
                    compare_native("score_output", skywork_logits)
                    flat_marker_rows = [
                        row
                        for marker_rows in marker_rows_by_candidate
                        for row in marker_rows
                    ]
                    if flat_marker_rows:
                        marker_index = torch.tensor(
                            flat_marker_rows,
                            dtype=torch.long,
                            device=self.device,
                        )
                        logits = skywork_logits.index_select(0, marker_index)
                        flat_scores.extend(self.backend._skywork_scores(logits))
                else:
                    for candidate_index, marker_rows in enumerate(
                        marker_rows_by_candidate
                    ):
                        if not marker_rows:
                            continue
                        marker_index = torch.tensor(
                            marker_rows,
                            dtype=torch.long,
                            device=self.device,
                        )
                        marker_hidden = hidden.index_select(0, marker_index)
                        if candidate_index == 0:
                            compare_native("marker_input", marker_hidden)
                        logits = self.model.score(marker_hidden)
                        if isinstance(logits, tuple):
                            logits = logits[0]
                        if candidate_index == 0:
                            compare_native("score_output", logits)
                        values = torch.softmax(
                            logits.float(), dim=-1
                        )[:, 0].cpu().tolist()
                        flat_scores.extend(values)
        finally:
            self.reference_linear_rows = previous_reference_rows

        if trie_host_slab is not None:
            for slot_id, (layer_id, copied) in trie_pending.items():
                copied.synchronize()
                trie_host_slab[layer_id].copy_(
                    self._stream_d2h_slots[slot_id, :, :unique_rows]
                )
            for candidate_index, candidate in enumerate(candidates):
                suffix_count = len(candidate.token_delta.suffix_ids)
                suffix_nodes = (
                    tuple(candidate_nodes[candidate_index][-suffix_count:])
                    if suffix_count else ()
                )
                self._full_trie_payload_records[
                    candidate.spec.candidate_id
                ] = (trie_host_slab, suffix_nodes)
            if telemetry is not None:
                transferred = trie_host_slab.numel() * trie_host_slab.element_size()
                telemetry.add("trie_payload_d2h_bytes", transferred)

        scores = {}
        offset = 0
        for candidate, count in zip(candidates, marker_counts):
            scores[candidate.spec.candidate_id] = tuple(
                flat_scores[offset:offset + count]
            )
            offset += count
        if telemetry is not None:
            telemetry.add("trie_unique_linear_rows", unique_rows)
            telemetry.add("trie_unique_attention_rows", unique_rows)
            telemetry.add("trie_expanded_attention_rows", expanded_rows)
        if diagnostic_native is not None:
            self.diagnostic_native_first_batch = None
        return scores

    def take_full_trie_payloads(
        self, candidate_ids: Sequence[int]
    ) -> Mapping[int, Mapping[int, tuple[object, object]]] | None:
        if candidate_ids and not self._full_trie_payload_records:
            return None
        missing = [
            candidate_id for candidate_id in candidate_ids
            if candidate_id not in self._full_trie_payload_records
        ]
        if missing:
            raise KeyError(f"full-trie payloads missing candidates: {missing}")
        payloads = {}
        for candidate_id in candidate_ids:
            host_slab, node_ids = self._full_trie_payload_records[candidate_id]
            if not node_ids:
                payloads[candidate_id] = {}
                continue
            node_index = self.torch.tensor(node_ids, dtype=self.torch.long)
            compact = self.torch.empty(
                (
                    self.num_layers,
                    2,
                    len(node_ids),
                    self.num_kv_heads,
                    self.head_dim,
                ),
                dtype=self.dtype,
                device="cpu",
            )
            for layer_id in range(self.num_layers):
                self.torch.index_select(
                    host_slab[layer_id, 0], 0, node_index,
                    out=compact[layer_id, 0],
                )
                self.torch.index_select(
                    host_slab[layer_id, 1], 0, node_index,
                    out=compact[layer_id, 1],
                )
            payloads[candidate_id] = {
                layer_id: (
                    compact[layer_id, 0].transpose(0, 1).unsqueeze(0),
                    compact[layer_id, 1].transpose(0, 1).unsqueeze(0),
                )
                for layer_id in range(self.num_layers)
            }
        self._full_trie_payload_records = {}
        return payloads

    def copy_candidate_payload_to_host(
        self,
        state: SuffixState,
        d2h_stream,
        telemetry: RuntimeTelemetry | None,
    ) -> tuple[dict[int, tuple[object, object]], object]:
        if self.stream_suffix_payload:
            raise RuntimeError(
                "suffix payload was already streamed during layer execution"
            )
        page_count = len(state.page_ids)
        host_slab = self.torch.empty(
            (
                self.num_layers,
                2,
                state.token_count,
                self.num_kv_heads,
                self.head_dim,
            ),
            dtype=self.dtype,
            device="cpu",
            pin_memory=True,
        )
        payload = {
            layer_id: (
                host_slab[layer_id, 0].transpose(0, 1).unsqueeze(0),
                host_slab[layer_id, 1].transpose(0, 1).unsqueeze(0),
            )
            for layer_id in range(self.num_layers)
        }
        transferred = host_slab.numel() * host_slab.element_size()
        packed = (
            self.num_layers
            * 2
            * page_count
            * self.block_size
            * self.num_kv_heads
            * self.head_dim
            * host_slab.element_size()
        )
        with self.torch.cuda.stream(d2h_stream):
            if state.ready_event is not None:
                d2h_stream.wait_event(state.ready_event)
            started = self.torch.cuda.Event(enable_timing=True)
            started.record(d2h_stream)
            page_ids = self.torch.tensor(
                state.page_ids,
                dtype=self.torch.long,
                device=self.device,
            )
            for layer_id, layer_cache in enumerate(self.suffix_cache):
                self.torch.index_select(
                    layer_cache[:, 0],
                    0,
                    page_ids,
                    out=self._commit_pack_keys[:page_count],
                )
                self.torch.index_select(
                    layer_cache[:, 1],
                    0,
                    page_ids,
                    out=self._commit_pack_values[:page_count],
                )
                host_slab[layer_id, 0].copy_(
                    self._commit_pack_keys[:page_count]
                    .flatten(0, 1)[:state.token_count],
                    non_blocking=True,
                )
                host_slab[layer_id, 1].copy_(
                    self._commit_pack_values[:page_count]
                    .flatten(0, 1)[:state.token_count],
                    non_blocking=True,
                )
            finished = self.torch.cuda.Event(enable_timing=True)
            finished.record(d2h_stream)
        if telemetry is not None:
            telemetry.add("d2h_bytes", transferred)
            telemetry.add("commit_pack_d2d_bytes", packed)
            telemetry.add_cuda_interval("d2h_cuda", started, finished)
        return payload, finished

    def copy_wave_payloads_to_host(
        self,
        states: Mapping[int, SuffixState],
        d2h_stream,
        telemetry: RuntimeTelemetry | None,
    ) -> tuple[dict[int, dict[int, tuple[object, object]]], object]:
        if self.stream_suffix_payload:
            raise RuntimeError(
                "suffix payload was already streamed during layer execution"
            )
        ordered_states = list(states.items())
        if not ordered_states:
            raise ValueError("cannot copy an empty survivor wave")
        if any(state.token_count <= 0 for _, state in ordered_states):
            raise ValueError("wave payload copy requires non-empty suffix states")

        total_tokens = sum(state.token_count for _, state in ordered_states)
        pack_capacity_tokens = (
            self._commit_pack_keys.shape[0] * self._commit_pack_keys.shape[1]
        )
        if total_tokens > pack_capacity_tokens:
            raise MemoryError(
                f"wave commit requires {total_tokens} tokens, pack capacity is "
                f"{pack_capacity_tokens}"
            )
        host_slab = self.torch.empty(
            (
                self.num_layers,
                2,
                total_tokens,
                self.num_kv_heads,
                self.head_dim,
            ),
            dtype=self.dtype,
            device="cpu",
            pin_memory=True,
        )

        payloads: dict[int, dict[int, tuple[object, object]]] = {}
        token_start = 0
        physical_token_ids: list[int] = []
        for candidate_id, state in ordered_states:
            token_end = token_start + state.token_count
            physical_token_ids.extend(
                state.page_ids[offset // self.block_size] * self.block_size
                + offset % self.block_size
                for offset in range(state.token_count)
            )
            payloads[candidate_id] = {
                layer_id: (
                    host_slab[layer_id, 0, token_start:token_end]
                    .transpose(0, 1)
                    .unsqueeze(0),
                    host_slab[layer_id, 1, token_start:token_end]
                    .transpose(0, 1)
                    .unsqueeze(0),
                )
                for layer_id in range(self.num_layers)
            }
            token_start = token_end

        transferred = host_slab.numel() * host_slab.element_size()
        packed = transferred
        with self.torch.cuda.stream(d2h_stream):
            for event in dict.fromkeys(
                state.ready_event
                for _, state in ordered_states
                if state.ready_event is not None
            ):
                d2h_stream.wait_event(event)
            started = self.torch.cuda.Event(enable_timing=True)
            started.record(d2h_stream)
            token_indices = self.torch.tensor(
                physical_token_ids,
                dtype=self.torch.long,
                device=self.device,
            )
            compact_keys = self._commit_pack_keys.flatten(0, 1)[:total_tokens]
            compact_values = self._commit_pack_values.flatten(0, 1)[:total_tokens]
            for layer_id, layer_cache in enumerate(self.suffix_cache):
                self.torch.index_select(
                    layer_cache[:, 0].flatten(0, 1),
                    0,
                    token_indices,
                    out=compact_keys,
                )
                self.torch.index_select(
                    layer_cache[:, 1].flatten(0, 1),
                    0,
                    token_indices,
                    out=compact_values,
                )
                host_slab[layer_id, 0].copy_(compact_keys, non_blocking=True)
                host_slab[layer_id, 1].copy_(compact_values, non_blocking=True)
            finished = self.torch.cuda.Event(enable_timing=True)
            finished.record(d2h_stream)
        for _, state in ordered_states:
            state.release_event = finished
        if telemetry is not None:
            telemetry.add("d2h_bytes", transferred)
            telemetry.add("commit_pack_d2d_bytes", packed)
            telemetry.add_cuda_interval("d2h_cuda", started, finished)
        return payloads, finished

    def extract_candidate_payload(
        self, state: SuffixState
    ) -> dict[int, tuple[object, object]]:
        payload = {}
        token_count = state.token_count
        for layer_id, layer_cache in enumerate(self.suffix_cache):
            keys = []
            values = []
            remaining = token_count
            for page_id in state.page_ids:
                take = min(remaining, self.block_size)
                keys.append(layer_cache[page_id, 0, :take])
                values.append(layer_cache[page_id, 1, :take])
                remaining -= take
            key = self.torch.cat(keys, dim=0).transpose(0, 1).unsqueeze(0)
            value = self.torch.cat(values, dim=0).transpose(0, 1).unsqueeze(0)
            payload[layer_id] = (key, value)
        return payload

    def _build_plans(self, candidates, suffix_states):
        torch = self.torch
        groups: dict[PrefixKey, list[PreparedCandidate]] = {}
        for candidate in candidates:
            prefix_key = (
                candidate.spec.parent_handle,
                candidate.token_delta.reuse_len,
                None if self.ancestry_coalescing else candidate.spec.candidate_id,
            )
            groups.setdefault(prefix_key, []).append(candidate)

        flat_candidates: list[PreparedCandidate] = []
        token_ids: list[int] = []
        positions: list[int] = []
        candidate_ranges: dict[int, tuple[int, int]] = {}
        for candidate in candidates:
            start = len(token_ids)
            suffix = candidate.token_delta.suffix_ids
            token_ids.extend(suffix)
            positions.extend(range(
                candidate.token_delta.reuse_len,
                candidate.token_delta.reuse_len + len(suffix),
            ))
            candidate_ranges[candidate.spec.candidate_id] = (start, len(token_ids))
            flat_candidates.append(candidate)

        plans = []
        for group_index, (prefix_key, siblings) in enumerate(groups.items()):
            lengths = [len(candidate.token_delta.suffix_ids) for candidate in siblings]
            qo = [0]
            page_ptr = [0]
            page_indices: list[int] = []
            last_page_len = []
            row_ranges = []
            for candidate, length in zip(siblings, lengths):
                qo.append(qo[-1] + length)
                pages = suffix_states[candidate.spec.candidate_id].page_ids
                page_indices.extend(pages)
                page_ptr.append(page_ptr[-1] + len(pages))
                last_page_len.append(length % self.block_size or self.block_size)
                row_ranges.append(candidate_ranges[candidate.spec.candidate_id])
            qo_tensor = torch.tensor(qo, dtype=torch.int32, device=self.device)
            page_ptr_tensor = torch.tensor(
                page_ptr, dtype=torch.int32, device=self.device
            )
            page_indices_tensor = torch.tensor(
                page_indices, dtype=torch.int32, device=self.device
            )
            last_page_tensor = torch.tensor(
                last_page_len, dtype=torch.int32, device=self.device
            )
            append_indptr = qo_tensor
            seq_lens = torch.tensor(lengths, dtype=torch.int32, device=self.device)
            batch_indices, append_positions = self.flashinfer.get_batch_indices_positions(
                append_indptr, seq_lens, qo[-1]
            )
            cascade_wrapper = self.flashinfer.BatchPrefillWithPagedKVCacheWrapper(
                self.workspace, "NHD"
            )
            cascade_wrapper.plan(
                qo_tensor,
                page_ptr_tensor,
                page_indices_tensor,
                last_page_tensor,
                self.num_qo_heads,
                self.num_kv_heads,
                self.head_dim,
                self.block_size,
                causal=True,
                sm_scale=self.head_dim ** -0.5,
                q_data_type=self.dtype,
                kv_data_type=self.dtype,
            )
            plans.append(ParentGroupPlan(
                prefix_key=prefix_key,
                candidates=tuple(siblings),
                row_ranges=tuple(row_ranges),
                qo_indptr=qo_tensor,
                page_indptr=page_ptr_tensor,
                page_indices=page_indices_tensor,
                last_page_len=last_page_tensor,
                batch_indices=batch_indices,
                positions=append_positions,
                cascade_wrapper=cascade_wrapper,
            ))
        return (
            plans,
            flat_candidates,
            torch.tensor(token_ids, dtype=torch.long, device=self.device),
            torch.tensor(positions, dtype=torch.long, device=self.device),
        )

    def _input_norm(self, layer, hidden, residual):
        if not self.vllm_layers:
            return layer.input_layernorm(hidden), hidden
        if residual is None:
            return layer.input_layernorm(hidden), hidden
        return layer.input_layernorm(hidden, residual)

    def _project_qkv(self, attn, hidden, positions):
        if self.vllm_layers:
            qkv = self._apply_linear(attn.qkv_proj, hidden)
            q, k, v = qkv.split(
                [attn.q_size, attn.kv_size, attn.kv_size], dim=-1
            )
            q, k = attn.rotary_emb(positions, q, k)
            return (
                q.view(-1, self.num_qo_heads, self.head_dim),
                k.view(-1, self.num_kv_heads, self.head_dim),
                v.view(-1, self.num_kv_heads, self.head_dim),
            )

        q = attn.q_proj(hidden).view(-1, self.num_qo_heads, self.head_dim)
        k = attn.k_proj(hidden).view(-1, self.num_kv_heads, self.head_dim)
        v = attn.v_proj(hidden).view(-1, self.num_kv_heads, self.head_dim)
        q, k = self._apply_rope(q, k, positions)
        return q, k, v

    def _finish_layer(self, layer, attn_output, residual):
        flattened = attn_output.reshape(-1, self.config.hidden_size)
        if self.vllm_layers:
            hidden = self._apply_linear(layer.self_attn.o_proj, flattened)
            hidden, residual = layer.post_attention_layernorm(hidden, residual)
            if (
                self.fixed_linear_rows is None
                and self.reference_linear_rows is None
            ):
                return layer.mlp(hidden), residual
            gate_up = self._apply_linear(layer.mlp.gate_up_proj, hidden)
            activated = layer.mlp.act_fn(gate_up)
            return self._apply_linear(layer.mlp.down_proj, activated), residual

        hidden = residual + layer.self_attn.o_proj(flattened)
        residual = hidden
        hidden = residual + layer.mlp(layer.post_attention_layernorm(hidden))
        return hidden, residual

    def _final_norm(self, hidden, residual):
        if self.vllm_layers:
            hidden, _ = self.base_model.norm(hidden, residual)
            return hidden
        return self.base_model.norm(hidden)

    def _apply_rope(self, q, k, positions):
        if self._inv_freq is None:
            raise RuntimeError("manual RoPE is only used by Transformers layers")
        freqs = self.torch.outer(positions.float(), self._inv_freq)
        embedding = self.torch.cat((freqs, freqs), dim=-1)
        cos = embedding.cos().to(q.dtype).unsqueeze(1)
        sin = embedding.sin().to(q.dtype).unsqueeze(1)
        return (
            q * cos + self._rotate_half(q) * sin,
            k * cos + self._rotate_half(k) * sin,
        )

    def _rotate_half(self, tensor):
        first, second = tensor.chunk(2, dim=-1)
        return self.torch.cat((-second, first), dim=-1)

    def _score_markers(self, candidates, hidden):
        scores = {}
        row_start = 0
        for candidate in candidates:
            suffix_len = len(candidate.token_delta.suffix_ids)
            local_offsets = [
                offset - candidate.token_delta.reuse_len
                for offset in candidate.token_delta.new_marker_offsets
            ]
            if local_offsets:
                marker_rows = hidden[
                    self.torch.tensor(
                        [row_start + offset for offset in local_offsets],
                        dtype=self.torch.long,
                        device=self.device,
                    )
                ]
                if self.backend.kind == "skywork":
                    logits = self._apply_linear(
                        self.model.v_head, marker_rows
                    )
                    values = self.backend._skywork_scores(logits)
                else:
                    if (
                        self.fixed_linear_rows is None
                        and self.reference_linear_rows is None
                    ):
                        values = (
                            self.backend._math_shepherd_scores(marker_rows)
                            .cpu()
                            .tolist()
                        )
                    else:
                        logits = self._apply_linear(
                            self.model.score, marker_rows
                        )
                        values = self.torch.softmax(
                            logits.float(), dim=-1
                        )[:, 0].cpu().tolist()
                scores[candidate.spec.candidate_id] = tuple(values)
            else:
                scores[candidate.spec.candidate_id] = ()
            row_start += suffix_len
        return scores

    def _apply_linear(self, module, tensor):
        reference_linear_rows = getattr(self, "reference_linear_rows", None)
        if reference_linear_rows is not None:
            from .reference_linear import reference_shape_linear

            if getattr(module, "skip_bias_add", False):
                raise NotImplementedError(
                    "reference-shape linear does not return a separate bias"
                )
            return reference_shape_linear(
                tensor.contiguous(),
                module.weight,
                getattr(module, "bias", None),
                reference_linear_rows,
                self.reference_linear_workspace,
            )
        target_rows = self.fixed_linear_rows
        if target_rows is None:
            output = module(tensor)
            return output[0] if isinstance(output, tuple) else output
        outputs = []
        for start in range(0, tensor.shape[0], target_rows):
            chunk = tensor[start:start + target_rows]
            if chunk.shape[0] < target_rows:
                padded = self.torch.zeros(
                    (target_rows, *tensor.shape[1:]),
                    dtype=tensor.dtype,
                    device=tensor.device,
                )
                padded[:chunk.shape[0]].copy_(chunk)
            else:
                padded = chunk
            output = module(padded)
            if isinstance(output, tuple):
                output = output[0]
            outputs.append(output[:chunk.shape[0]])
        return outputs[0] if len(outputs) == 1 else self.torch.cat(outputs)

    def _gather_rows(self, tensor, ranges):
        if len(ranges) == 1:
            start, end = ranges[0]
            return tensor[start:end]
        return self.torch.cat([tensor[start:end] for start, end in ranges], dim=0)

    @staticmethod
    def _interval_overlap_ms(origin, left_intervals, right_intervals):
        left = [
            (origin.elapsed_time(start), origin.elapsed_time(end))
            for start, end in left_intervals
        ]
        right = [
            (origin.elapsed_time(start), origin.elapsed_time(end))
            for start, end in right_intervals
        ]
        return sum(
            max(0.0, min(left_end, right_end) - max(left_start, right_start))
            for left_start, left_end in left
            for right_start, right_end in right
        )

    @staticmethod
    def _scatter_rows(destination, ranges, source):
        source_offset = 0
        for start, end in ranges:
            length = end - start
            destination[start:end].copy_(source[source_offset:source_offset + length])
            source_offset += length
