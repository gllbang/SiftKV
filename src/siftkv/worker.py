from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping, Sequence

from .continuation_store import ContinuationStore, VerifierHandle
from .frontier import BOUNDARY_REFINEMENT_WIDTH
from .pooling_adapters import (
    MathShepherdAdapter,
    PRMPoolingAdapter,
    SkyworkAdapter,
    make_pooling_adapter,
)
from .protocol import CandidateSpec, ReducerSpec, ScoreSelectResult
from .runtime import PreparedCandidate, SelectionRuntime
from .score_ledger import ScoreLedger
from .suffix_arena import SuffixArena, SuffixState
from .telemetry import RuntimeTelemetry
from .verifier_runner import LayerStreamedVerifierRunner


# The no-ancestry ablation materializes every branch independently.  Keep its
# internal exact-scoring waves smaller than the public wave capacity so that a
# long frontier cannot exhaust the verifier's activation workspace.  This is
# an execution safeguard only; the manifest's requested capacity remains
# unchanged for experiment comparability.
NO_ANCESTRY_FULL_TRIE_TOKEN_CAPACITY = 256


def _full_trie_token_capacity(config) -> int | None:
    requested = getattr(config, "wave_token_capacity", None)
    if requested is None:
        return None
    if not getattr(config, "ancestry_coalescing", True):
        return min(requested, NO_ANCESTRY_FULL_TRIE_TOKEN_CAPACITY)
    return requested
from .wave_planner import VerificationWave, WavePlanner
from siftkv.models.math_shepherd_vllm import (
    MATH_SHEPHERD_BAD_TOKEN_ID,
    MATH_SHEPHERD_GOOD_TOKEN_ID,
)


def resolve_model_path(model_path: str) -> str:
    path = Path(model_path)
    if path.exists():
        return str(path)
    model_root = Path(
        os.environ.get(
            "SIFTKV_MODEL_ROOT",
            Path(__file__).resolve().parents[2] / "checkpoints",
        )
    )
    local = model_root / path.name
    if local.exists():
        return str(local)
    raise FileNotFoundError(
        f"model {model_path} is not available under {model_root}"
    )


@dataclass(slots=True)
class SearchContext:
    problem_id: int
    adapter: PRMPoolingAdapter
    store: ContinuationStore
    runtime: SelectionRuntime


def _exact_first_enabled(config) -> bool:
    return (
        config.continuation_ledger
        and getattr(config, "exact_refiner", "trie") == "trie"
        and config.policy == "retain_frontier"
        and not getattr(config, "canonical_fixed_shape", False)
    )


def _continuation_payload_budget_bytes(config) -> int:
    capacity_gb = (
        config.lmcache_capacity_gb
        if getattr(config, "payload_backend", "torch") == "lmcache"
        else config.continuation_payload_budget_gb
    )
    return int(capacity_gb * 2**30)


class IncrementalPRMBackend:
    """Exact causal append backend; host state is stored as unique KV segments.

    Formal runs bind to the verifier already loaded by vLLM.  Loading a
    Transformers model remains available for the standalone executor
    microbenchmarks, but it is deliberately not used by the E2E SiftKV path.
    """

    def __init__(self, model_path: str, tokenizer=None, vllm_runtime=None):
        import torch

        self.torch = torch
        self.model_path = resolve_model_path(model_path)
        self.vllm_runtime = vllm_runtime
        self.framework = "vllm" if vllm_runtime is not None else "transformers"
        if tokenizer is None:
            from transformers import AutoTokenizer

            tokenizer = AutoTokenizer.from_pretrained(
                self.model_path, trust_remote_code=True, local_files_only=True
            )
        self.tokenizer = tokenizer
        if self.model_path.endswith("Skywork-o1-Open-PRM-Qwen-2.5-1.5B"):
            self.kind = "skywork"
        elif self.model_path.endswith("math-shepherd-mistral-7b-prm"):
            self.kind = "math_shepherd"
        else:
            raise NotImplementedError(f"unsupported PRM model: {self.model_path}")

        if vllm_runtime is not None:
            executor = vllm_runtime.llm_engine.model_executor
            if not hasattr(executor, "driver_worker"):
                raise RuntimeError(
                    "SiftKV currently requires vLLM's single-GPU in-process "
                    "executor so it can reuse the loaded verifier layers"
                )
            worker = executor.driver_worker
            self.model = worker.model_runner.model
            if self.model is None:
                raise RuntimeError("vLLM verifier model is not loaded")
            self.device = next(self.model.parameters()).device
        else:
            from transformers import AutoModel, AutoModelForCausalLM

            self.device = torch.device("cuda:0")
            if self.kind == "skywork":
                self.model = AutoModel.from_pretrained(
                    self.model_path,
                    trust_remote_code=True,
                    local_files_only=True,
                    torch_dtype=torch.bfloat16,
                    attn_implementation="sdpa",
                )
            else:
                self.model = AutoModelForCausalLM.from_pretrained(
                    self.model_path,
                    local_files_only=True,
                    torch_dtype=torch.bfloat16,
                    attn_implementation="sdpa",
                    low_cpu_mem_usage=True,
                )
            self.model.eval().to(self.device)
        self.telemetry: RuntimeTelemetry | None = None
        self.layer_streamed_runner: LayerStreamedVerifierRunner | None = None
        self.continuation_ledger = True
        self.refinement_question: str | None = None
        self.refinement_system_prompt = ""
        self.d2h_stream = torch.cuda.Stream(device=self.device)

    def configure_executor(self, config) -> None:
        self.continuation_ledger = getattr(config, "continuation_ledger", True)
        if config.executor == "hf_sdpa":
            if self.framework == "vllm" and self.continuation_ledger:
                raise ValueError(
                    "hf_sdpa cannot reuse vLLM verifier layers; select "
                    "layer_streamed_flashinfer for the formal SiftKV path"
                )
            self.layer_streamed_runner = None
            return
        if not self.continuation_ledger:
            self.layer_streamed_runner = None
            return
        element_size = next(self.model.parameters()).element_size()
        head_dim = int(self.model.config.hidden_size // self.model.config.num_attention_heads)
        stream_suffix_payload = getattr(config, "stream_suffix_payload", True)
        capture_full_trie_payload = (
            getattr(config, "exact_first_materialization", "kv") == "kv"
            and getattr(config, "ancestry_coalescing", True)
        )
        continuation_payload_budget_bytes = int(
            getattr(config, "continuation_payload_budget_gb", 4.0) * 2**30
        )
        cached_layers = 1 if stream_suffix_payload else int(
            self.model.config.num_hidden_layers
        )
        arena_bytes = (
            cached_layers
            * config.suffix_arena_pages
            * 2
            * config.block_size
            * int(self.model.config.num_key_value_heads)
            * head_dim
            * element_size
        )
        workspace_bytes = config.flashinfer_workspace_mb * 1024 * 1024
        free_bytes, _ = self.torch.cuda.mem_get_info(self.device)
        if arena_bytes + workspace_bytes > free_bytes:
            raise MemoryError(
                "SiftKV physical suffix arena requires "
                f"{(arena_bytes + workspace_bytes) / 2**30:.2f} GiB but only "
                f"{free_bytes / 2**30:.2f} GiB is free; configure fewer pages"
            )
        self.layer_streamed_runner = LayerStreamedVerifierRunner(
            self,
            capacity_pages=config.suffix_arena_pages,
            block_size=config.block_size,
            workspace_bytes=workspace_bytes,
            ancestry_coalescing=getattr(config, "ancestry_coalescing", True),
            fixed_linear_rows=(
                getattr(config, "fixed_linear_rows", 4096)
                if getattr(config, "canonical_fixed_shape", False)
                else None
            ),
            reference_linear_rows=getattr(
                config, "reference_linear_rows", None
            ),
            direct_combined_attention=getattr(
                config, "direct_combined_attention", False
            ),
            paged_root_attention=getattr(
                config, "paged_root_attention", False
            ),
            stream_suffix_payload=stream_suffix_payload,
            capture_full_trie_payload=capture_full_trie_payload,
            trie_payload_min_candidates=getattr(
                config, "trie_payload_min_candidates", 64
            ),
            continuation_payload_budget_bytes=(
                continuation_payload_budget_bytes
            ),
            full_trie_token_capacity=_full_trie_token_capacity(config),
            exact_score_batch_tokens=getattr(
                config, "exact_score_batch_tokens", None
            ),
        )

    @property
    def base_model(self):
        return self.model.model

    @property
    def num_layers(self) -> int:
        return int(self.model.config.num_hidden_layers)

    def root_prefill(
        self, token_ids: Sequence[int]
    ) -> Mapping[int, tuple[object, object]]:
        if self.layer_streamed_runner is not None:
            return self.layer_streamed_runner.prefill_root(token_ids, self.telemetry)
        torch = self.torch
        input_ids = torch.tensor([token_ids], dtype=torch.long, device=self.device)
        with torch.inference_mode():
            outputs = self._base_forward(input_ids, past_key_values=None)
        legacy = self._legacy_cache(outputs.past_key_values)
        return self._copy_cache_slice_to_host(legacy, 0, len(token_ids))

    def score_wave(
        self,
        store: ContinuationStore,
        wave: VerificationWave,
        candidates: Sequence[PreparedCandidate],
        suffix_states: Mapping[int, SuffixState],
    ) -> Mapping[int, Sequence[float]]:
        if not self.continuation_ledger:
            if self.framework == "vllm":
                return self._score_full_vllm(candidates, suffix_states)
            scores: dict[int, Sequence[float]] = {}
            for candidate in candidates:
                input_ids = self.torch.tensor(
                    [candidate.child_ids], dtype=self.torch.long, device=self.device
                )
                with self.torch.inference_mode():
                    outputs = self._forward(input_ids, past_key_values=None)
                scores[candidate.spec.candidate_id] = self._marker_scores(
                    outputs,
                    candidate.token_delta.new_marker_offsets,
                    reuse_len=0,
                )
                suffix_states[candidate.spec.candidate_id].payload = {}
                if self.telemetry is not None:
                    self.telemetry.add(
                        "linear_tokens_processed", len(candidate.child_ids)
                    )
            return scores
        if self.layer_streamed_runner is not None:
            return self.layer_streamed_runner.score_wave(
                store,
                wave,
                candidates,
                suffix_states,
                self.telemetry,
            )
        by_parent_and_reuse: dict[tuple[int, int], list[PreparedCandidate]] = {}
        for candidate in candidates:
            key = (
                candidate.spec.parent_handle,
                candidate.token_delta.reuse_len,
            )
            by_parent_and_reuse.setdefault(key, []).append(candidate)

        scores: dict[int, Sequence[float]] = {}
        for (parent_handle, reuse_len), siblings in by_parent_and_reuse.items():
            parent_cache = self._restore_parent_cache(
                store, parent_handle, reuse_len
            )
            for candidate in siblings:
                suffix_ids = candidate.token_delta.suffix_ids
                if suffix_ids:
                    input_ids = self.torch.tensor(
                        [suffix_ids], dtype=self.torch.long, device=self.device
                    )
                    with self.torch.inference_mode():
                        outputs = self._forward(
                            input_ids, past_key_values=parent_cache
                        )
                    scores[candidate.spec.candidate_id] = self._marker_scores(
                        outputs,
                        candidate.token_delta.new_marker_offsets,
                        reuse_len,
                    )
                    legacy = self._legacy_cache(outputs.past_key_values)
                    suffix_states[candidate.spec.candidate_id].payload = (
                        self._cache_slice(legacy, reuse_len, len(suffix_ids))
                    )
                else:
                    scores[candidate.spec.candidate_id] = ()
                    suffix_states[candidate.spec.candidate_id].payload = {}
                if self.telemetry is not None:
                    self.telemetry.add("linear_tokens_processed", len(suffix_ids))
            del parent_cache
        return scores

    def _score_full_vllm(
        self,
        candidates: Sequence[PreparedCandidate],
        suffix_states: Mapping[int, SuffixState],
    ) -> Mapping[int, Sequence[float]]:
        scores = self.refine_boundary(candidates)
        for candidate in candidates:
            suffix_states[candidate.spec.candidate_id].payload = {}
            if self.telemetry is not None:
                self.telemetry.add(
                    "linear_tokens_processed", len(candidate.child_ids)
                )
        return scores

    def refine_boundary(
        self, candidates: Sequence[PreparedCandidate]
    ) -> Mapping[int, Sequence[float]]:
        if not candidates:
            return {}
        if self.framework != "vllm":
            raise RuntimeError("native boundary refinement requires vLLM layers")
        if self.refinement_question is None:
            raise RuntimeError("boundary refinement has no active search context")
        outputs = self.vllm_runtime.score_token_ids(
            [candidate.child_ids for candidate in candidates],
            [candidate.child_marker_offsets for candidate in candidates],
            use_tqdm=False,
        )
        return {
            candidate.spec.candidate_id: tuple(output)
            for candidate, output in zip(candidates, outputs, strict=True)
        }

    def refine_full_trie(
        self, candidates: Sequence[PreparedCandidate]
    ) -> Mapping[int, Sequence[float]]:
        if self.layer_streamed_runner is None:
            raise RuntimeError("full-trie refinement requires the streamed runner")
        return self.layer_streamed_runner.score_full_trie(
            candidates, self.telemetry
        )

    def commit_survivor(
        self,
        store: ContinuationStore,
        candidate: PreparedCandidate,
        ledger: ScoreLedger,
        suffix_state: SuffixState,
    ) -> VerifierHandle:
        payload = suffix_state.payload
        if not candidate.token_delta.suffix_ids:
            return store.commit_child(
                candidate.spec.parent_handle, (), ledger
            )
        if self.layer_streamed_runner is not None:
            if payload:
                host_payload = payload
                ready_event = suffix_state.ready_event
            else:
                host_payload, ready_event = (
                    self.layer_streamed_runner.copy_candidate_payload_to_host(
                        suffix_state, self.d2h_stream, self.telemetry
                    )
                )
            suffix_state.release_event = ready_event
            return store.commit_child(
                candidate.spec.parent_handle,
                candidate.token_delta.suffix_ids,
                ledger,
                layer_payloads=host_payload,
                ready_event=ready_event,
            )
        if not isinstance(payload, dict):
            raise RuntimeError("survivor has no materialized suffix KV")
        host_payload = self._copy_payload_to_host(payload)
        return store.commit_child(
            candidate.spec.parent_handle,
            candidate.token_delta.suffix_ids,
            ledger,
            layer_payloads=host_payload,
        )

    def commit_survivors(
        self,
        store: ContinuationStore,
        candidates: Sequence[PreparedCandidate],
        ledgers: Mapping[int, ScoreLedger],
        suffix_states: Mapping[int, SuffixState],
    ) -> Mapping[int, VerifierHandle]:
        if self.layer_streamed_runner is None:
            return {
                candidate.spec.candidate_id: self.commit_survivor(
                    store,
                    candidate,
                    ledgers[candidate.spec.candidate_id],
                    suffix_states[candidate.spec.candidate_id],
                )
                for candidate in candidates
            }

        nonempty_states = {
            candidate.spec.candidate_id: suffix_states[candidate.spec.candidate_id]
            for candidate in candidates
            if candidate.token_delta.suffix_ids
        }
        host_payloads = {}
        ready_event = None
        if nonempty_states:
            streamed_payloads = all(
                bool(state.payload) for state in nonempty_states.values()
            )
            if streamed_payloads:
                host_payloads = {
                    candidate_id: state.payload
                    for candidate_id, state in nonempty_states.items()
                }
                ready_events = tuple(dict.fromkeys(
                    state.ready_event
                    for state in nonempty_states.values()
                    if state.ready_event is not None
                ))
                if len(ready_events) != 1:
                    raise RuntimeError(
                        "streamed survivor wave must share one ready event"
                    )
                ready_event = ready_events[0]
                for state in nonempty_states.values():
                    state.release_event = ready_event
            else:
                host_payloads, ready_event = (
                    self.layer_streamed_runner.copy_wave_payloads_to_host(
                        nonempty_states, self.d2h_stream, self.telemetry
                    )
                )

        handles = {}
        for candidate in candidates:
            candidate_id = candidate.spec.candidate_id
            suffix_ids = candidate.token_delta.suffix_ids
            handles[candidate_id] = store.commit_child(
                candidate.spec.parent_handle,
                suffix_ids,
                ledgers[candidate_id],
                layer_payloads=(
                    host_payloads[candidate_id] if suffix_ids else None
                ),
                ready_event=ready_event if suffix_ids else None,
            )
        return handles

    def commit_full_trie_survivors(
        self,
        store: ContinuationStore,
        candidates: Sequence[PreparedCandidate],
        ledgers: Mapping[int, ScoreLedger],
    ) -> Mapping[int, VerifierHandle] | None:
        if self.layer_streamed_runner is None:
            raise RuntimeError("full-trie payload commit requires streamed runner")
        candidate_ids = [
            candidate.spec.candidate_id for candidate in candidates
        ]
        payloads = self.layer_streamed_runner.take_full_trie_payloads(
            candidate_ids
        )
        if payloads is None:
            return None
        handles = {}
        for candidate in candidates:
            candidate_id = candidate.spec.candidate_id
            suffix_ids = candidate.token_delta.suffix_ids
            handles[candidate_id] = store.commit_child(
                candidate.spec.parent_handle,
                suffix_ids,
                ledgers[candidate_id],
                layer_payloads=(payloads[candidate_id] if suffix_ids else None),
            )
        return handles

    def _forward(self, input_ids, past_key_values):
        if getattr(self, "framework", "transformers") == "vllm":
            raise RuntimeError(
                "direct full forward is not supported on vLLM layers; use the "
                "vLLM pooling engine or the layer-streamed executor"
            )
        if self.kind == "skywork":
            return self.model.model(
                input_ids=input_ids,
                past_key_values=past_key_values,
                use_cache=True,
                return_dict=True,
            )
        if past_key_values is not None:
            from transformers.cache_utils import Cache, DynamicCache

            if not isinstance(past_key_values, Cache):
                # DynamicCache is mutated by LlamaModel.forward. Build one per
                # request so sibling candidates can share an immutable legacy
                # parent cache without appending to each other's histories.
                past_key_values = DynamicCache.from_legacy_cache(
                    past_key_values
                )
        return self.model.model(
            input_ids=input_ids,
            past_key_values=past_key_values,
            use_cache=True,
            return_dict=True,
        )

    def _base_forward(self, input_ids, past_key_values):
        if getattr(self, "framework", "transformers") == "vllm":
            raise RuntimeError(
                "direct full forward is not supported on vLLM layers"
            )
        return self.model.model(
            input_ids=input_ids,
            past_key_values=past_key_values,
            use_cache=True,
            return_dict=True,
        )

    def _marker_scores(self, outputs, marker_offsets, reuse_len):
        with self.torch.inference_mode():
            local_offsets = [offset - reuse_len for offset in marker_offsets]
            if not local_offsets:
                return ()
            if (
                self.kind == "skywork"
                and any(
                    offset < 0 or offset >= outputs.last_hidden_state.shape[1]
                    for offset in local_offsets
                )
            ):
                raise RuntimeError("Skywork marker is outside suffix hidden states")
            if self.kind == "skywork":
                hidden = outputs.last_hidden_state[0, local_offsets]
                return self._skywork_scores(self.model.v_head(hidden))
            hidden = outputs.last_hidden_state[0, local_offsets]
            return tuple(
                self._math_shepherd_scores(hidden).cpu().tolist()
            )

    def _math_shepherd_scores(self, hidden):
        if getattr(self, "framework", "transformers") == "vllm":
            logits, _ = self.model.score(hidden)
            return self.torch.softmax(logits.float(), dim=-1)[:, 0]
        logits = self.model.lm_head(hidden)
        pair = logits[
            :, [MATH_SHEPHERD_GOOD_TOKEN_ID, MATH_SHEPHERD_BAD_TOKEN_ID]
        ].float()
        return self.torch.softmax(pair, dim=-1)[:, 0]

    @staticmethod
    def _skywork_scores(logits):
        from models.reward_utils import sigmoid

        raw_values = logits.squeeze(-1).detach().cpu().tolist()
        return tuple(sigmoid(float(value)) for value in raw_values)

    def _restore_parent_cache(
        self, store: ContinuationStore, handle_id: int, reuse_len: int
    ):
        layers: list[tuple[object, object]] = []
        transferred = 0
        for layer_id in range(self.num_layers):
            keys = []
            values = []
            remaining = reuse_len
            for node_id in store.path(handle_id):
                node = store.get_node(node_id)
                if remaining <= 0:
                    break
                take = min(node.token_count, remaining)
                key, value = node.layer_payloads[layer_id]
                keys.append(key[..., :take, :])
                values.append(value[..., :take, :])
                remaining -= take
            if remaining:
                raise RuntimeError("continuation tree is shorter than requested LCP")
            if not keys:
                root = store.get_node(store.path(handle_id)[0])
                template_key, template_value = root.layer_payloads[layer_id]
                keys = [template_key[..., :0, :]]
                values = [template_value[..., :0, :]]
            key_host = self.torch.cat(keys, dim=-2) if len(keys) > 1 else keys[0]
            value_host = self.torch.cat(values, dim=-2) if len(values) > 1 else values[0]
            key_gpu = key_host.to(self.device, non_blocking=True)
            value_gpu = value_host.to(self.device, non_blocking=True)
            transferred += key_host.numel() * key_host.element_size()
            transferred += value_host.numel() * value_host.element_size()
            layers.append((key_gpu, value_gpu))
        self.torch.cuda.current_stream().synchronize()
        if self.telemetry is not None:
            self.telemetry.add("h2d_bytes", transferred)
        return tuple(layers)

    @staticmethod
    def _legacy_cache(cache):
        return cache.to_legacy_cache() if hasattr(cache, "to_legacy_cache") else cache

    @staticmethod
    def _cache_slice(cache, start: int, length: int):
        return {
            layer_id: (
                key[..., start:start + length, :].detach().clone(),
                value[..., start:start + length, :].detach().clone(),
            )
            for layer_id, (key, value) in enumerate(cache)
        }

    def _copy_cache_slice_to_host(self, cache, start: int, length: int):
        return self._copy_payload_to_host(self._cache_slice(cache, start, length))

    def _copy_payload_to_host(self, payload):
        host_payload = {}
        transferred = 0
        for layer_id, (key, value) in payload.items():
            key_host = self.torch.empty_like(key, device="cpu", pin_memory=True)
            value_host = self.torch.empty_like(value, device="cpu", pin_memory=True)
            key_host.copy_(key, non_blocking=True)
            value_host.copy_(value, non_blocking=True)
            transferred += key.numel() * key.element_size()
            transferred += value.numel() * value.element_size()
            host_payload[layer_id] = (key_host, value_host)
        self.torch.cuda.current_stream().synchronize()
        if self.telemetry is not None:
            self.telemetry.add("d2h_bytes", transferred)
        return host_payload


class SiftKVWorkerRuntime:
    def __init__(
        self,
        model,
        tokenizer,
        model_path: str,
        system_prompt: str,
        config,
    ) -> None:
        self.backend = IncrementalPRMBackend(
            model_path, tokenizer=tokenizer, vllm_runtime=model
        )
        self.backend.configure_executor(config)
        self.tokenizer = self.backend.tokenizer
        self.model_path = model_path
        self.system_prompt = system_prompt
        self.config = config
        self.contexts: dict[int, SearchContext] = {}
        self.active_problem_id: int | None = None

    @classmethod
    def from_pretrained(cls, model_path: str, system_prompt: str, config):
        instance = cls.__new__(cls)
        instance.backend = IncrementalPRMBackend(model_path)
        instance.backend.configure_executor(config)
        instance.tokenizer = instance.backend.tokenizer
        instance.model_path = model_path
        instance.system_prompt = system_prompt
        instance.config = config
        instance.contexts = {}
        instance.active_problem_id = None
        return instance

    def init_context(self, problem_id: int, question: str) -> int:
        if problem_id in self.contexts:
            raise ValueError(f"problem {problem_id} already has a continuation tree")
        adapter = make_pooling_adapter(
            self.model_path, self.tokenizer, question, self.system_prompt
        )
        self.backend.refinement_question = question
        self.backend.refinement_system_prompt = self.system_prompt
        root_ids, _ = adapter.root()
        telemetry = RuntimeTelemetry()
        self.backend.telemetry = telemetry
        root_payload = (
            self.backend.root_prefill(root_ids)
            if self.config.continuation_ledger
            else {}
        )
        payload_store = None
        if getattr(self.config, "payload_backend", "torch") == "lmcache":
            from .lmcache_store import LMCacheLayerwiseStore

            payload_store = LMCacheLayerwiseStore(
                self.model_path,
                int(self.config.lmcache_capacity_gb * 2**30),
                telemetry=telemetry,
            )
        store = ContinuationStore(payload_store=payload_store)
        try:
            root = store.create_root(
                root_ids,
                ScoreLedger(),
                adapter.config_fingerprint,
                layer_payloads=root_payload,
            )
        except Exception:
            store.clear()
            raise
        arena = SuffixArena(
            self.config.suffix_arena_pages, self.config.block_size
        )
        effective_wave_token_capacity = self.config.wave_token_capacity
        if getattr(self.config, "payload_backend", "torch") == "lmcache":
            effective_wave_token_capacity = min(
                effective_wave_token_capacity, 2048
            )
            telemetry.add(
                "lmcache_requested_wave_token_capacity",
                self.config.wave_token_capacity,
            )
            telemetry.add(
                "lmcache_effective_wave_token_capacity",
                effective_wave_token_capacity,
            )
            telemetry.add(
                "lmcache_wave_capacity_clamped",
                int(effective_wave_token_capacity < self.config.wave_token_capacity),
            )
        planner = WavePlanner(
            effective_wave_token_capacity,
            self.config.suffix_arena_pages,
        )
        runtime = SelectionRuntime(
            store,
            arena,
            planner,
            adapter.encode,
            lambda wave, candidates, suffix_states: self.backend.score_wave(
                store, wave, candidates, suffix_states
            ),
            telemetry=telemetry,
            encode_many=getattr(adapter, "encode_many", None),
            policy=self.config.policy,
            continuation_ledger=self.config.continuation_ledger,
            tie_refinement_policy=getattr(
                self.config, "tie_refinement_policy", "full_fallback"
            ),
            boundary_refinement_width=getattr(
                self.config,
                "boundary_refinement_width",
                BOUNDARY_REFINEMENT_WIDTH,
            ),
            exact_first=_exact_first_enabled(self.config),
            exact_first_materialization=getattr(
                self.config, "exact_first_materialization", "kv"
            ),
            continuation_payload_budget_bytes=(
                _continuation_payload_budget_bytes(self.config)
            ),
            continuation_payload_bytes_per_token=(
                self.backend.num_layers
                * 2
                * int(self.backend.model.config.num_key_value_heads)
                * int(
                    self.backend.model.config.hidden_size
                    // self.backend.model.config.num_attention_heads
                )
                * next(self.backend.model.parameters()).element_size()
            ),
            ancestry_coalescing=getattr(
                self.config, "ancestry_coalescing", True
            ),
            capacity_fallback_kind=(
                "lmcache"
                if getattr(self.config, "payload_backend", "torch") == "lmcache"
                else "store_all"
                if self.config.policy == "store_all"
                else None
            ),
            refine_boundary=(
                (
                    self.backend.refine_full_trie
                    if self.config.continuation_ledger
                    and getattr(self.config, "exact_refiner", "trie") == "trie"
                    else self.backend.refine_boundary
                )
                if self.backend.framework == "vllm"
                and (
                    not self.config.continuation_ledger
                    or not getattr(self.config, "canonical_fixed_shape", False)
                    or getattr(
                        self.config,
                        "tie_refinement_policy",
                        "full_fallback",
                    ) == "boundary_only"
                )
                else None
            ),
            fallback_refine_boundary=(
                self.backend.refine_boundary
                if (
                    getattr(self.config, "payload_backend", "torch") == "lmcache"
                    or self.config.policy == "store_all"
                )
                else None
            ),
            commit=lambda candidate, ledger, suffix_state: (
                self.backend.commit_survivor(
                    store, candidate, ledger, suffix_state
                )
                if self.config.continuation_ledger
                else store.retain_handle(
                    candidate.spec.parent_handle, ledger=ScoreLedger()
                )
            ),
            commit_batch=(
                lambda candidates, ledgers, suffix_states: (
                    self.backend.commit_survivors(
                        store, candidates, ledgers, suffix_states
                    )
                )
                if self.config.continuation_ledger
                else None
            ),
            commit_precomputed=(
                (
                    lambda candidates, ledgers: (
                        self.backend.commit_full_trie_survivors(
                            store, candidates, ledgers
                        )
                    )
                )
                if self.config.continuation_ledger and (
                    getattr(self.config, "exact_refiner", "trie") == "trie"
                    and getattr(self.config, "stream_suffix_payload", True)
                    and getattr(
                        self.config, "exact_first_materialization", "kv"
                    ) == "kv"
                )
                else None
            ),
        )
        self.contexts[problem_id] = SearchContext(
            problem_id, adapter, store, runtime
        )
        self.active_problem_id = problem_id
        return root.handle_id

    def score_select(
        self,
        candidates: Sequence[CandidateSpec],
        reducer: ReducerSpec,
        aggregation: str,
    ) -> ScoreSelectResult:
        if self.active_problem_id is None:
            raise RuntimeError("init_context must be called before score_select")
        context = self.contexts[self.active_problem_id]
        return context.runtime.score_select(
            candidates,
            reducer,
            aggregation,
            config_fingerprint=context.adapter.config_fingerprint,
        )

    def score_candidates(
        self,
        candidates: Sequence[CandidateSpec],
        aggregation: str,
    ) -> ScoreSelectResult:
        """Score and materialize every live candidate for a generic cache."""
        if getattr(self.config, "payload_backend", "torch") != "lmcache":
            raise RuntimeError("generic candidate scoring is restricted to LMCache")
        live_candidates = sum(not candidate.completed for candidate in candidates)
        return self.score_select(
            candidates,
            ReducerSpec.global_topk(max(1, live_candidates)),
            aggregation,
        )

    def release_handles(self, handle_ids: Sequence[int]) -> dict[str, float | int]:
        if self.active_problem_id is None:
            raise RuntimeError("init_context must be called before releasing handles")
        context = self.contexts[self.active_problem_id]
        for handle_id in sorted(set(handle_ids)):
            context.store.release_handle(handle_id)
        context.runtime.telemetry.add(
            "lmcache_controller_loser_handles_released", len(set(handle_ids))
        )
        return context.runtime.telemetry.snapshot(synchronize_cuda=True)

    def release_search(self, problem_id: int) -> None:
        context = self.contexts.pop(problem_id, None)
        if context is None:
            return
        context.store.clear()
        if self.active_problem_id == problem_id:
            self.active_problem_id = None
        self.backend.telemetry = None
        self.backend.refinement_question = None
        self.backend.torch.cuda.empty_cache()
