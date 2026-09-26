from __future__ import annotations

from collections import deque
from dataclasses import dataclass, replace
from typing import Callable, Mapping, Protocol, Sequence

from .continuation_store import ContinuationStore, VerifierHandle
from .frontier import (
    BOUNDARY_REFINEMENT_WIDTH,
    CandidateState,
    SelectionFrontier,
    boundary_candidate_ids,
)
from .protocol import CandidateSpec, ReducerSpec, ScoreSelectResult
from .score_ledger import Aggregation, ScoreLedger
from .suffix_arena import SuffixArena, SuffixState
from .telemetry import RuntimeTelemetry
from .token_commit import TokenDelta, commit_tokens
from .wave_planner import CandidateWork, VerificationWave, WavePlanner


EncodeResult = tuple[Sequence[int], Sequence[int]]
EncodeCallback = Callable[[str], EncodeResult]
EncodeManyCallback = Callable[[Sequence[str]], Sequence[EncodeResult]]


@dataclass(frozen=True, slots=True)
class PreparedCandidate:
    spec: CandidateSpec
    child_ids: tuple[int, ...]
    child_marker_offsets: tuple[int, ...]
    token_delta: TokenDelta
    base_ledger: ScoreLedger


class WaveScorer(Protocol):
    def __call__(
        self,
        wave: VerificationWave,
        candidates: Sequence[PreparedCandidate],
        suffix_states: Mapping[int, SuffixState],
    ) -> Mapping[int, Sequence[float]]: ...


CommitCallback = Callable[
    [PreparedCandidate, ScoreLedger, SuffixState], VerifierHandle
]
BatchCommitCallback = Callable[
    [
        Sequence[PreparedCandidate],
        Mapping[int, ScoreLedger],
        Mapping[int, SuffixState],
    ],
    Mapping[int, VerifierHandle],
]
PrecomputedCommitCallback = Callable[
    [Sequence[PreparedCandidate], Mapping[int, ScoreLedger]],
    Mapping[int, VerifierHandle] | None,
]
BoundaryRefiner = Callable[
    [Sequence[PreparedCandidate]], Mapping[int, Sequence[float]]
]


class SelectionRuntime:
    """One exact score/select transaction over a continuation tree."""

    def __init__(
        self,
        store: ContinuationStore,
        arena: SuffixArena,
        wave_planner: WavePlanner,
        encode: EncodeCallback,
        score_wave: WaveScorer,
        *,
        telemetry: RuntimeTelemetry | None = None,
        encode_many: EncodeManyCallback | None = None,
        commit: CommitCallback | None = None,
        commit_batch: BatchCommitCallback | None = None,
        commit_precomputed: PrecomputedCommitCallback | None = None,
        refine_boundary: BoundaryRefiner | None = None,
        fallback_refine_boundary: BoundaryRefiner | None = None,
        policy: str = "retain_frontier",
        continuation_ledger: bool = True,
        tie_refinement_policy: str = "full_fallback",
        boundary_refinement_width: int = BOUNDARY_REFINEMENT_WIDTH,
        exact_first: bool = False,
        exact_first_materialization: str = "kv",
        continuation_payload_budget_bytes: int | None = None,
        continuation_payload_bytes_per_token: int = 0,
        ancestry_coalescing: bool = True,
        capacity_fallback_kind: str | None = None,
    ) -> None:
        if policy not in {"retain_frontier", "store_all", "recompute_winners"}:
            raise ValueError(f"unknown suffix materialization policy: {policy}")
        if tie_refinement_policy not in {"full_fallback", "boundary_only"}:
            raise ValueError(
                f"unknown tie refinement policy: {tie_refinement_policy}"
            )
        if boundary_refinement_width <= 0:
            raise ValueError("boundary refinement width must be positive")
        self.store = store
        self.arena = arena
        self.wave_planner = wave_planner
        self.encode = encode
        self.score_wave = score_wave
        self.telemetry = telemetry or RuntimeTelemetry()
        self.encode_many = encode_many
        self.commit = commit or self._commit_metadata
        self.commit_batch = commit_batch
        self.commit_precomputed = commit_precomputed
        self.refine_boundary = refine_boundary
        self.fallback_refine_boundary = fallback_refine_boundary
        self.policy = policy
        self.continuation_ledger = continuation_ledger
        self.tie_refinement_policy = tie_refinement_policy
        self.boundary_refinement_width = boundary_refinement_width
        self.exact_first = exact_first
        if exact_first_materialization not in {"kv", "token_only"}:
            raise ValueError("unknown exact-first materialization policy")
        self.exact_first_materialization = exact_first_materialization
        self.continuation_payload_budget_bytes = (
            continuation_payload_budget_bytes
        )
        self.continuation_payload_bytes_per_token = (
            continuation_payload_bytes_per_token
        )
        self.ancestry_coalescing = ancestry_coalescing
        self.capacity_fallback_kind = capacity_fallback_kind

    def score_select(
        self,
        candidates: Sequence[CandidateSpec],
        reducer: ReducerSpec,
        aggregation: Aggregation,
        *,
        config_fingerprint: bytes,
    ) -> ScoreSelectResult:
        if not candidates:
            return ScoreSelectResult({}, {}, {}, (), {}, runtime_stats={})
        candidate_ids = [candidate.candidate_id for candidate in candidates]
        if len(candidate_ids) != len(set(candidate_ids)):
            raise ValueError("candidate IDs must be unique within a round")

        with self.telemetry.time("prepare"):
            prepared = self._prepare(candidates, config_fingerprint)
        prepared_by_id = {
            candidate.spec.candidate_id: candidate for candidate in prepared
        }
        ancestry_depths = {
            parent_handle: len(self.store.path(parent_handle))
            for parent_handle in {
                candidate.spec.parent_handle for candidate in prepared
            }
        }
        candidate_stats = {
            candidate.spec.candidate_id: {
                "full_tokens": len(candidate.child_ids),
                "historical_tokens": candidate.token_delta.reuse_len,
                "suffix_tokens": len(candidate.token_delta.suffix_ids),
                "total_markers": len(candidate.child_marker_offsets),
                "new_markers": len(candidate.token_delta.new_marker_offsets),
                "selection_markers": candidate.spec.selection_marker_count,
                "ancestry_depth": ancestry_depths[candidate.spec.parent_handle],
            }
            for candidate in prepared
        }
        if self.exact_first or not self.continuation_ledger:
            if self.refine_boundary is None:
                raise RuntimeError("full-batch execution requires an exact refiner")
            if self.continuation_ledger and self.policy != "retain_frontier":
                raise RuntimeError(
                    "exact-first execution currently requires retain_frontier"
                )
            return self._score_select_exact_first(
                candidates,
                prepared,
                reducer,
                aggregation,
                candidate_stats,
            )
        works = [
            CandidateWork(
                candidate_id=candidate.spec.candidate_id,
                parent_handle=candidate.spec.parent_handle,
                parent_path=self.store.path(candidate.spec.parent_handle),
                suffix_token_count=len(candidate.token_delta.suffix_ids),
                suffix_page_count=self.arena.pages_for(
                    len(candidate.token_delta.suffix_ids)
                ),
                planning_token_count=(
                    None
                    if self.ancestry_coalescing
                    else candidate.token_delta.reuse_len
                    + len(candidate.token_delta.suffix_ids)
                ),
            )
            for candidate in prepared
        ]
        pending_waves = deque(self.wave_planner.plan(works))
        frontier = SelectionFrontier(
            self._shadow_reducer(reducer, self.boundary_refinement_width)
            if self.refine_boundary is not None else reducer
        )
        raw_new_scores: dict[int, tuple[float, ...]] = {}
        aggregate_scores: dict[int, float] = {}
        ledger_scores: dict[int, tuple[float, ...]] = {}
        child_ledgers: dict[int, ScoreLedger] = {}
        completed_ids: list[int] = []
        materialized_handles: dict[int, VerifierHandle] = {}
        store_all_payload_bytes = self.store.host_payload_bytes
        self._observe_host_memory()

        def spill_oldest_store_all_candidate() -> None:
            nonlocal store_all_payload_bytes
            spill_id = next(iter(materialized_handles))
            spilled = materialized_handles.pop(spill_id)
            self.store.release_handle(spilled.handle_id)
            spill_tokens = len(
                prepared_by_id[spill_id].token_delta.suffix_ids
            )
            store_all_payload_bytes = max(
                0,
                store_all_payload_bytes
                - spill_tokens * self.continuation_payload_bytes_per_token,
            )
            self.telemetry.add("store_all_capacity_spill_candidates", 1)
            self.telemetry.add("store_all_capacity_spill_tokens", spill_tokens)

        while pending_waves:
            wave = pending_waves.popleft()
            available_pages = self.arena.capacity_pages - self.arena.used_pages
            minimum_wave_pages = max(
                work.suffix_page_count for work in wave.candidates
            )
            if (
                self.policy == "retain_frontier"
                and minimum_wave_pages > available_pages
            ):
                with self.telemetry.time("capacity_spill"):
                    for state in frontier.states():
                        candidate_id = state.candidate_id
                        if candidate_id not in self.arena.owner_ids:
                            continue
                        candidate = prepared_by_id[candidate_id]
                        suffix_state = self.arena.get(candidate_id)
                        materialized_handles[candidate_id] = self.commit(
                            candidate, child_ledgers[candidate_id], suffix_state
                        )
                        self._observe_host_memory()
                        self.telemetry.add("capacity_spill_candidates", 1)
                        self.telemetry.add(
                            "capacity_spill_tokens", suffix_state.token_count
                        )
                        self.telemetry.add(
                            "materialized_suffix_tokens_committed",
                            suffix_state.token_count,
                        )
                        released = self.arena.release(candidate_id)
                        released.payload = None
                        available_pages = (
                            self.arena.capacity_pages - self.arena.used_pages
                        )
                        if minimum_wave_pages <= available_pages:
                            break
            if wave.page_count > available_pages:
                if available_pages <= 0:
                    raise MemoryError(
                        "selection frontier exhausted the suffix arena; increase "
                        "suffix_arena_pages or reduce the reducer frontier"
                    )
                split_waves = WavePlanner(
                    self.wave_planner.token_capacity,
                    available_pages,
                ).plan(wave.candidates)
                pending_waves.extendleft(reversed(split_waves))
                self.telemetry.add("capacity_replan_events", 1)
                continue
            wave_candidates = [
                prepared_by_id[work.candidate_id] for work in wave.candidates
            ]
            suffix_states = {
                work.candidate_id: self.arena.allocate(
                    work.candidate_id, work.suffix_token_count
                )
                for work in wave.candidates
            }
            self.telemetry.observe_peak("suffix_pages", self.arena.used_pages)
            with self.telemetry.time("verifier"):
                wave_scores = self.score_wave(
                    wave, wave_candidates, suffix_states
                )
            expected_ids = {work.candidate_id for work in wave.candidates}
            if set(wave_scores) != expected_ids:
                raise ValueError("wave scorer returned a different candidate set")

            states: list[CandidateState] = []
            for candidate in wave_candidates:
                candidate_id = candidate.spec.candidate_id
                scores = tuple(float(value) for value in wave_scores[candidate_id])
                if len(scores) != len(candidate.token_delta.new_marker_offsets):
                    raise ValueError(
                        f"candidate {candidate_id} produced {len(scores)} scores for "
                        f"{len(candidate.token_delta.new_marker_offsets)} new markers"
                    )
                if candidate.spec.requires_scoring:
                    ledger = candidate.base_ledger.append(
                        candidate.token_delta.new_marker_offsets, scores
                    ).advance_cursor(candidate.spec.selection_marker_count)
                else:
                    cached = self.store.get_handle(
                        candidate.spec.parent_handle
                    ).ledger
                    if cached.count > len(candidate.child_marker_offsets):
                        raise ValueError(
                            f"candidate {candidate_id} has fewer child markers than "
                            "its cached FastTTS score ledger"
                        )
                    ledger = ScoreLedger(
                        candidate.child_marker_offsets[:cached.count],
                        cached.raw_scores,
                        candidate.spec.selection_marker_count,
                    )
                    self.telemetry.add("cached_score_candidates", 1)
                score = ledger.aggregate(aggregation)
                raw_new_scores[candidate_id] = scores
                aggregate_scores[candidate_id] = score
                # Full FastTTS keeps preverified lookahead markers in all_scores
                # and uses them to skip redundant verification in later rounds.
                # Selection still aggregates only through logical_marker_cursor.
                ledger_scores[candidate_id] = tuple(ledger.raw_scores)
                child_ledgers[candidate_id] = ledger
                if candidate.spec.completed:
                    completed_ids.append(candidate_id)
                states.append(CandidateState(
                    candidate_id=candidate_id,
                    score=score,
                    parent_handle=candidate.spec.parent_handle,
                    suffix_state=suffix_states[candidate_id],
                    partition_id=candidate.spec.partition_id,
                    completed=candidate.spec.completed,
                ))

            _, evicted = frontier.update(states)
            if self.policy == "store_all":
                for candidate in wave_candidates:
                    candidate_id = candidate.spec.candidate_id
                    suffix_state = suffix_states[candidate_id]
                    suffix_payload_bytes = (
                        suffix_state.token_count
                        * self.continuation_payload_bytes_per_token
                    )
                    budget = self.continuation_payload_budget_bytes
                    while (
                        budget is not None
                        and store_all_payload_bytes + suffix_payload_bytes > budget
                    ):
                        if not materialized_handles:
                            if self.fallback_refine_boundary is not None:
                                return self._fallback_to_no_continuation(
                                    prepared,
                                    reducer,
                                    aggregation,
                                    candidate_stats,
                                    materialized_handles,
                                )
                            raise MemoryError(
                                "store-all continuation payload exceeds its budget"
                            )
                        spill_oldest_store_all_candidate()
                        self.telemetry.add("store_all_payload_budget_spills", 1)
                    while True:
                        try:
                            handle = self.commit(
                                candidate,
                                child_ledgers[candidate_id],
                                suffix_state,
                            )
                            break
                        except MemoryError:
                            if not materialized_handles:
                                if self.fallback_refine_boundary is not None:
                                    return self._fallback_to_no_continuation(
                                        prepared,
                                        reducer,
                                        aggregation,
                                        candidate_stats,
                                        materialized_handles,
                                    )
                                raise
                            # Eviction is score-agnostic; a selected entry is
                            # rematerialized after the reducer chooses winners.
                            spill_oldest_store_all_candidate()
                    store_all_payload_bytes += suffix_payload_bytes
                    self._observe_host_memory()
                    self.telemetry.add(
                        "materialized_suffix_tokens_committed",
                        suffix_state.token_count,
                    )
                    materialized_handles[candidate_id] = handle
            if self.policy == "retain_frontier":
                release_ids = [state.candidate_id for state in evicted]
            else:
                release_ids = [candidate.spec.candidate_id for candidate in wave_candidates]
            for candidate_id in release_ids:
                if candidate_id in self.arena.owner_ids:
                    released = self.arena.release(candidate_id)
                    released.payload = None
                if (
                    self.policy == "retain_frontier"
                    and candidate_id in materialized_handles
                ):
                    self.store.release_handle(
                        materialized_handles.pop(candidate_id).handle_id
                    )
            self.telemetry.add("verification_waves", 1)
            self.telemetry.add("suffix_tokens_processed", wave.token_count)
            self.telemetry.add("ancestry_union_segments", len(wave.ancestry_union))

        if self.refine_boundary is not None:
            selection_states = [
                CandidateState(
                    candidate_id=state.candidate_id,
                    score=aggregate_scores[state.candidate_id],
                    parent_handle=state.parent_handle,
                    suffix_state=state.suffix_state,
                    partition_id=state.partition_id,
                    completed=state.completed,
                )
                for state in frontier.states()
            ]
            terminal_refinement_ids = tuple(
                candidate.spec.candidate_id
                for candidate in prepared
                if candidate.spec.completed and candidate.spec.requires_scoring
            ) if not selection_states else ()
            if terminal_refinement_ids:
                with self.telemetry.time("terminal_refinement"):
                    terminal_scores = self.refine_boundary([
                        prepared_by_id[candidate_id]
                        for candidate_id in terminal_refinement_ids
                    ])
                if set(terminal_scores) != set(terminal_refinement_ids):
                    raise ValueError(
                        "terminal refiner returned a different candidate set"
                    )
                self.telemetry.add(
                    "terminal_refinement_candidates",
                    len(terminal_refinement_ids),
                )
                self.telemetry.add(
                    "terminal_refinement_full_tokens",
                    sum(
                        len(prepared_by_id[candidate_id].child_ids)
                        for candidate_id in terminal_refinement_ids
                    ),
                )
                self._observe_refinement_disagreement(
                    "terminal_refinement",
                    terminal_refinement_ids,
                    terminal_scores,
                    prepared_by_id,
                    raw_new_scores,
                )
                self._apply_refined_scores(
                    terminal_refinement_ids,
                    terminal_scores,
                    prepared_by_id,
                    aggregation,
                    raw_new_scores,
                    aggregate_scores,
                    ledger_scores,
                    child_ledgers,
                )
            cutoff_tied = self._cutoff_is_tied(selection_states, reducer)
            diagnostic_boundary_only = (
                self.tie_refinement_policy == "boundary_only"
            )
            if (
                not terminal_refinement_ids
                and (not cutoff_tied or diagnostic_boundary_only)
            ):
                boundary_ids = tuple(
                    candidate_id
                    for candidate_id in boundary_candidate_ids(
                        frontier.states(),
                        reducer,
                        width=self.boundary_refinement_width,
                    )
                    if prepared_by_id[candidate_id].spec.requires_scoring
                )
                refined_scores = {}
                if boundary_ids:
                    with self.telemetry.time("boundary_refinement"):
                        refined_scores = self.refine_boundary([
                            prepared_by_id[candidate_id]
                            for candidate_id in boundary_ids
                        ])
                if set(refined_scores) != set(boundary_ids):
                    raise ValueError(
                        "boundary refiner returned a different candidate set"
                    )
                self.telemetry.add(
                    "boundary_refinement_candidates", len(boundary_ids)
                )
                self.telemetry.add(
                    "boundary_refinement_full_tokens",
                    sum(
                        len(prepared_by_id[item].child_ids)
                        for item in boundary_ids
                    ),
                )
                self._observe_refinement_disagreement(
                    "boundary_refinement",
                    boundary_ids,
                    refined_scores,
                    prepared_by_id,
                    raw_new_scores,
                )
                self._apply_refined_scores(
                    boundary_ids,
                    refined_scores,
                    prepared_by_id,
                    aggregation,
                    raw_new_scores,
                    aggregate_scores,
                    ledger_scores,
                    child_ledgers,
                )
                selection_states = [
                    CandidateState(
                        candidate_id=state.candidate_id,
                        score=aggregate_scores[state.candidate_id],
                        parent_handle=state.parent_handle,
                        suffix_state=state.suffix_state,
                        partition_id=state.partition_id,
                        completed=state.completed,
                    )
                    for state in frontier.states()
                ]
                cutoff_tied = self._cutoff_is_tied(selection_states, reducer)
            if (
                not terminal_refinement_ids
                and cutoff_tied
                and not diagnostic_boundary_only
            ):
                exact_ids = tuple(
                    candidate.spec.candidate_id
                    for candidate in prepared
                    if candidate.spec.requires_scoring
                )
                exact_scores = {}
                if exact_ids:
                    with self.telemetry.time("exact_tie_fallback"):
                        exact_scores = self.refine_boundary([
                            prepared_by_id[candidate_id]
                            for candidate_id in exact_ids
                        ])
                if set(exact_scores) != set(exact_ids):
                    raise ValueError(
                        "exact tie refiner returned a different candidate set"
                    )
                self.telemetry.add(
                    "exact_tie_fallback_candidates", len(exact_ids)
                )
                self.telemetry.add(
                    "exact_tie_fallback_full_tokens",
                    sum(
                        len(prepared_by_id[candidate_id].child_ids)
                        for candidate_id in exact_ids
                    ),
                )
                self._observe_refinement_disagreement(
                    "exact_tie_fallback",
                    exact_ids,
                    exact_scores,
                    prepared_by_id,
                    raw_new_scores,
                )
                self._apply_refined_scores(
                    exact_ids,
                    exact_scores,
                    prepared_by_id,
                    aggregation,
                    raw_new_scores,
                    aggregate_scores,
                    ledger_scores,
                    child_ledgers,
                )
                selection_states = [
                    CandidateState(
                        candidate_id=candidate.spec.candidate_id,
                        score=aggregate_scores[candidate.spec.candidate_id],
                        parent_handle=candidate.spec.parent_handle,
                        suffix_state=(
                            self.arena.get(candidate.spec.candidate_id)
                            if candidate.spec.candidate_id in self.arena.owner_ids
                            else None
                        ),
                        partition_id=candidate.spec.partition_id,
                        completed=candidate.spec.completed,
                    )
                    for candidate in prepared
                ]
            elif not terminal_refinement_ids and diagnostic_boundary_only:
                # This mode measures the trajectory and cost of a small native
                # refinement window. Candidates outside it have no exact
                # cutoff certificate, so this is never the production default.
                self.telemetry.add("diagnostic_boundary_only_transactions", 1)
                self.telemetry.add(
                    "diagnostic_boundary_only_cutoff_tied",
                    int(cutoff_tied),
                )

            final_frontier = SelectionFrontier(reducer)
            final_frontier.update(selection_states)
            if self.policy == "retain_frontier":
                final_ids = set(final_frontier.selected_ids())
                for candidate_id in tuple(self.arena.owner_ids):
                    if candidate_id not in final_ids:
                        released = self.arena.release(candidate_id)
                        released.payload = None
                for candidate_id in tuple(materialized_handles):
                    if candidate_id not in final_ids:
                        self.store.release_handle(
                            materialized_handles.pop(candidate_id).handle_id
                        )
            frontier = final_frontier

        child_handles: dict[int, int] = {}
        selected_ids = frontier.selected_ids()
        if self.policy == "retain_frontier":
            missing_state_ids = []
            for state in frontier.states():
                candidate = prepared_by_id[state.candidate_id]
                if state.candidate_id in materialized_handles:
                    handle = materialized_handles.pop(state.candidate_id)
                    self.store.replace_handle_ledger(
                        handle.handle_id, child_ledgers[state.candidate_id]
                    )
                    child_handles[state.candidate_id] = handle.handle_id
                    self.telemetry.add(
                        "survivor_suffix_tokens_committed",
                        len(candidate.token_delta.suffix_ids),
                    )
                    continue
                if state.candidate_id not in self.arena.owner_ids:
                    missing_state_ids.append(state.candidate_id)
                    continue
                suffix_state = self.arena.get(state.candidate_id)
                handle = self.commit(
                    candidate, child_ledgers[state.candidate_id], suffix_state
                )
                self._observe_host_memory()
                child_handles[state.candidate_id] = handle.handle_id
                self.telemetry.add(
                    "materialized_suffix_tokens_committed", suffix_state.token_count
                )
                self.telemetry.add(
                    "survivor_suffix_tokens_committed", suffix_state.token_count
                )
                released = self.arena.release(state.candidate_id)
                released.payload = None
            if missing_state_ids:
                missing_set = set(missing_state_ids)
                missing_works = [
                    work for work in works if work.candidate_id in missing_set
                ]
                with self.telemetry.time("tie_fallback_recompute"):
                    for recompute_wave in self.wave_planner.plan(missing_works):
                        recompute_candidates = [
                            prepared_by_id[work.candidate_id]
                            for work in recompute_wave.candidates
                        ]
                        recompute_states = {
                            work.candidate_id: self.arena.allocate(
                                work.candidate_id, work.suffix_token_count
                            )
                            for work in recompute_wave.candidates
                        }
                        self.score_wave(
                            recompute_wave,
                            recompute_candidates,
                            recompute_states,
                        )
                        for candidate in recompute_candidates:
                            candidate_id = candidate.spec.candidate_id
                            suffix_state = recompute_states[candidate_id]
                            handle = self.commit(
                                candidate,
                                child_ledgers[candidate_id],
                                suffix_state,
                            )
                            self._observe_host_memory()
                            child_handles[candidate_id] = handle.handle_id
                            self.telemetry.add(
                                "materialized_suffix_tokens_committed",
                                suffix_state.token_count,
                            )
                            self.telemetry.add(
                                "survivor_suffix_tokens_committed",
                                suffix_state.token_count,
                            )
                            released = self.arena.release(candidate_id)
                            released.payload = None
                        self.telemetry.add("tie_fallback_recompute_waves", 1)
                        self.telemetry.add(
                            "tie_fallback_recompute_tokens",
                            recompute_wave.token_count,
                        )
        elif self.policy == "store_all":
            selected_set = set(selected_ids)
            for candidate_id, handle in tuple(materialized_handles.items()):
                if candidate_id in selected_set:
                    self.store.replace_handle_ledger(
                        handle.handle_id, child_ledgers[candidate_id]
                    )
                    child_handles[candidate_id] = handle.handle_id
                    self.telemetry.add(
                        "survivor_suffix_tokens_committed",
                        len(prepared_by_id[candidate_id].token_delta.suffix_ids),
                    )
                else:
                    self.store.release_handle(handle.handle_id)
                    materialized_handles.pop(candidate_id)
            missing_ids = selected_set - set(child_handles)
            if missing_ids:
                missing_works = [
                    work for work in works if work.candidate_id in missing_ids
                ]
                with self.telemetry.time("store_all_winner_rematerialization"):
                    for recompute_wave in self.wave_planner.plan(missing_works):
                        recompute_candidates = [
                            prepared_by_id[work.candidate_id]
                            for work in recompute_wave.candidates
                        ]
                        recompute_states = {
                            work.candidate_id: self.arena.allocate(
                                work.candidate_id, work.suffix_token_count
                            )
                            for work in recompute_wave.candidates
                        }
                        self.score_wave(
                            recompute_wave, recompute_candidates, recompute_states
                        )
                        for candidate in recompute_candidates:
                            candidate_id = candidate.spec.candidate_id
                            suffix_state = recompute_states[candidate_id]
                            try:
                                handle = self.commit(
                                    candidate,
                                    child_ledgers[candidate_id],
                                    suffix_state,
                                )
                            except MemoryError:
                                if self.fallback_refine_boundary is None:
                                    raise
                                return self._fallback_to_no_continuation(
                                    prepared,
                                    reducer,
                                    aggregation,
                                    candidate_stats,
                                    materialized_handles,
                                )
                            self._observe_host_memory()
                            child_handles[candidate_id] = handle.handle_id
                            self.telemetry.add(
                                "materialized_suffix_tokens_committed",
                                suffix_state.token_count,
                            )
                            self.telemetry.add(
                                "survivor_suffix_tokens_committed",
                                suffix_state.token_count,
                            )
                            released = self.arena.release(candidate_id)
                            released.payload = None
                        self.telemetry.add(
                            "store_all_winner_rematerialization_waves", 1
                        )
                        self.telemetry.add(
                            "store_all_winner_rematerialization_tokens",
                            recompute_wave.token_count,
                        )
        else:
            selected_works = [
                work for work in works if work.candidate_id in set(selected_ids)
            ]
            with self.telemetry.time("winner_recompute"):
                for recompute_wave in self.wave_planner.plan(selected_works):
                    recompute_candidates = [
                        prepared_by_id[work.candidate_id]
                        for work in recompute_wave.candidates
                    ]
                    recompute_states = {
                        work.candidate_id: self.arena.allocate(
                            work.candidate_id, work.suffix_token_count
                        )
                        for work in recompute_wave.candidates
                    }
                    self.score_wave(
                        recompute_wave, recompute_candidates, recompute_states
                    )
                    for candidate in recompute_candidates:
                        candidate_id = candidate.spec.candidate_id
                        suffix_state = recompute_states[candidate_id]
                        handle = self.commit(
                            candidate, child_ledgers[candidate_id], suffix_state
                        )
                        self._observe_host_memory()
                        child_handles[candidate_id] = handle.handle_id
                        self.telemetry.add(
                            "materialized_suffix_tokens_committed",
                            suffix_state.token_count,
                        )
                        self.telemetry.add(
                            "survivor_suffix_tokens_committed",
                            suffix_state.token_count,
                        )
                        released = self.arena.release(candidate_id)
                        released.payload = None
                    self.telemetry.add("winner_recompute_waves", 1)
                    self.telemetry.add(
                        "winner_recompute_tokens", recompute_wave.token_count
                    )

        if self.arena.owner_ids:
            raise RuntimeError("score_select leaked suffix pages")
        for parent_handle in sorted({
            candidate.parent_handle for candidate in candidates
        }):
            self.store.release_handle(parent_handle)
        self.telemetry.add("candidates_scored", len(candidates))
        self.telemetry.add("candidates_selected", len(child_handles))
        return ScoreSelectResult(
            raw_new_scores=raw_new_scores,
            ledger_scores=ledger_scores,
            aggregate_scores=aggregate_scores,
            selected_candidate_ids=selected_ids,
            child_handles=child_handles,
            completed_candidate_ids=tuple(sorted(completed_ids)),
            candidate_stats=candidate_stats,
            runtime_stats=self.telemetry.snapshot(synchronize_cuda=True),
        )

    def _fallback_to_no_continuation(
        self,
        prepared: Sequence[PreparedCandidate],
        reducer: ReducerSpec,
        aggregation: Aggregation,
        candidate_stats: Mapping[int, Mapping[str, int]],
        materialized_handles: Mapping[int, VerifierHandle],
    ) -> ScoreSelectResult:
        for handle in materialized_handles.values():
            try:
                self.store.release_handle(handle.handle_id)
            except KeyError:
                pass
        for candidate_id in tuple(self.arena.owner_ids):
            released = self.arena.release(candidate_id)
            released.payload = None
        self.store.drop_payloads()
        self.continuation_ledger = False
        self.exact_first = False
        self.refine_boundary = self.fallback_refine_boundary
        self.telemetry.add("continuation_capacity_fallbacks", 1)
        if self.capacity_fallback_kind is not None:
            self.telemetry.add(
                f"{self.capacity_fallback_kind}_capacity_fallbacks", 1
            )
            self.telemetry.add(
                f"{self.capacity_fallback_kind}_no_ledger_fallback", 1
            )
        return self._score_select_exact_first(
            [candidate.spec for candidate in prepared],
            prepared,
            reducer,
            aggregation,
            candidate_stats,
        )

    def _score_select_exact_first(
        self,
        candidates: Sequence[CandidateSpec],
        prepared: Sequence[PreparedCandidate],
        reducer: ReducerSpec,
        aggregation: Aggregation,
        candidate_stats: Mapping[int, Mapping[str, int]],
    ) -> ScoreSelectResult:
        prepared_by_id = {
            candidate.spec.candidate_id: candidate for candidate in prepared
        }
        exact_candidates = [
            candidate for candidate in prepared
            if candidate.spec.requires_scoring
        ]
        refinement_candidates = exact_candidates
        with self.telemetry.time("exact_first_refiner"):
            refinement_scores = self.refine_boundary(refinement_candidates)
        refinement_ids = tuple(
            candidate.spec.candidate_id for candidate in refinement_candidates
        )
        if set(refinement_scores) != set(refinement_ids):
            raise ValueError("exact-first refiner returned a different candidate set")
        exact_ids = tuple(
            candidate.spec.candidate_id for candidate in exact_candidates
        )
        exact_scores = {
            candidate_id: refinement_scores[candidate_id]
            for candidate_id in exact_ids
        }

        raw_new_scores: dict[int, tuple[float, ...]] = {}
        aggregate_scores: dict[int, float] = {}
        ledger_scores: dict[int, tuple[float, ...]] = {}
        child_ledgers: dict[int, ScoreLedger] = {}
        self._apply_refined_scores(
            exact_ids,
            exact_scores,
            prepared_by_id,
            aggregation,
            raw_new_scores,
            aggregate_scores,
            ledger_scores,
            child_ledgers,
        )

        for candidate in prepared:
            if candidate.spec.requires_scoring:
                continue
            candidate_id = candidate.spec.candidate_id
            if self.continuation_ledger:
                cached_scores = tuple(self.store.get_handle(
                    candidate.spec.parent_handle
                ).ledger.raw_scores)
            else:
                cached_scores = tuple(candidate.spec.controller_scores)
            if len(cached_scores) > len(candidate.child_marker_offsets):
                raise ValueError(
                    f"candidate {candidate_id} has fewer child markers than "
                    "its cached FastTTS score ledger"
                )
            ledger = ScoreLedger(
                candidate.child_marker_offsets[:len(cached_scores)],
                cached_scores,
                candidate.spec.selection_marker_count,
            )
            raw_new_scores[candidate_id] = ()
            aggregate_scores[candidate_id] = ledger.aggregate(aggregation)
            ledger_scores[candidate_id] = tuple(ledger.raw_scores)
            child_ledgers[candidate_id] = ledger
            self.telemetry.add("cached_score_candidates", 1)

        states = [
            CandidateState(
                candidate_id=candidate.spec.candidate_id,
                score=aggregate_scores[candidate.spec.candidate_id],
                parent_handle=candidate.spec.parent_handle,
                partition_id=candidate.spec.partition_id,
                completed=candidate.spec.completed,
            )
            for candidate in prepared
        ]
        frontier = SelectionFrontier(reducer)
        frontier.update(states)
        selected_ids = frontier.selected_ids()
        selected_set = set(selected_ids)
        selected_works = [
            CandidateWork(
                candidate_id=candidate.spec.candidate_id,
                parent_handle=candidate.spec.parent_handle,
                parent_path=self.store.path(candidate.spec.parent_handle),
                suffix_token_count=len(candidate.token_delta.suffix_ids),
                suffix_page_count=self.arena.pages_for(
                    len(candidate.token_delta.suffix_ids)
                ),
            )
            for candidate in prepared
            if candidate.spec.candidate_id in selected_set
        ]

        if self.exact_first_materialization == "kv":
            projected_payload_bytes = (
                self.store.host_payload_bytes
                + sum(work.suffix_token_count for work in selected_works)
                * self.continuation_payload_bytes_per_token
            )
            self.telemetry.observe_peak(
                "projected_continuation_payload_bytes",
                projected_payload_bytes,
            )
            budget = self.continuation_payload_budget_bytes
            if budget is not None and projected_payload_bytes > budget:
                self.store.drop_payloads()
                self.exact_first_materialization = "token_only"
                self.telemetry.add("continuation_payload_budget_fallbacks", 1)
                self.telemetry.add("continuation_payloads_dropped", 1)
                self.telemetry.add(
                    "continuation_payload_budget_bytes", budget
                )

        child_handles: dict[int, int] = {}
        if not self.continuation_ledger:
            for candidate_id in selected_ids:
                candidate = prepared_by_id[candidate_id]
                child_handles[candidate_id] = self.store.retain_handle(
                    candidate.spec.parent_handle,
                    ledger=ScoreLedger(),
                ).handle_id
            self.telemetry.add("no_ledger_survivors", len(selected_ids))
        elif self.exact_first_materialization == "token_only":
            for candidate_id in selected_ids:
                candidate = prepared_by_id[candidate_id]
                child_handles[candidate_id] = self.store.commit_child(
                    candidate.spec.parent_handle,
                    candidate.token_delta.suffix_ids,
                    child_ledgers[candidate_id],
                ).handle_id
                suffix_tokens = len(candidate.token_delta.suffix_ids)
                self.telemetry.add("token_only_continuation_survivors", 1)
                self.telemetry.add(
                    "continuation_materialization_skipped_tokens", suffix_tokens
                )
            self.telemetry.add("cost_aware_token_only_rounds", 1)
            self._observe_host_memory()
        elif self.commit_precomputed is not None:
            exact_set = set(exact_ids)
            precomputed_candidates = [
                prepared_by_id[candidate_id]
                for candidate_id in selected_ids
                if candidate_id in exact_set
            ]
            with self.telemetry.time("exact_first_materialization"):
                with self.telemetry.time("survivor_commit"):
                    precomputed_result = self.commit_precomputed(
                        precomputed_candidates, child_ledgers
                    )
                if precomputed_result is None:
                    handles = {}
                    fallback_works = list(selected_works)
                    precomputed_candidates = []
                    exact_set = set()
                else:
                    handles = dict(precomputed_result)
                    fallback_works = [
                        work for work in selected_works
                        if work.candidate_id not in exact_set
                    ]
                self._materialize_exact_first_survivors(
                    fallback_works,
                    prepared_by_id,
                    child_ledgers,
                    child_handles,
                )
            expected_precomputed = {
                candidate.spec.candidate_id
                for candidate in precomputed_candidates
            }
            if set(handles) != expected_precomputed:
                raise ValueError(
                    "exact-first precomputed commit returned a different "
                    "candidate set"
                )
            child_handles.update(
                (candidate_id, handle.handle_id)
                for candidate_id, handle in handles.items()
            )
            for candidate in precomputed_candidates:
                suffix_tokens = len(candidate.token_delta.suffix_ids)
                self.telemetry.add(
                    "materialized_suffix_tokens_committed", suffix_tokens
                )
                self.telemetry.add(
                    "survivor_suffix_tokens_committed", suffix_tokens
                )
            self.telemetry.add(
                "trie_payload_survivors", len(precomputed_candidates)
            )
        else:
            with self.telemetry.time("exact_first_materialization"):
                self._materialize_exact_first_survivors(
                    selected_works,
                    prepared_by_id,
                    child_ledgers,
                    child_handles,
                )

        if self.arena.owner_ids:
            raise RuntimeError("exact-first score_select leaked suffix pages")
        for parent_handle in sorted({
            candidate.parent_handle for candidate in candidates
        }):
            self.store.release_handle(parent_handle)
        self.telemetry.add("exact_first_candidates", len(exact_candidates))
        self.telemetry.add(
            "exact_first_full_tokens",
            sum(len(candidate.child_ids) for candidate in refinement_candidates),
        )
        self.telemetry.add("candidates_scored", len(candidates))
        self.telemetry.add("candidates_selected", len(child_handles))
        return ScoreSelectResult(
            raw_new_scores=raw_new_scores,
            ledger_scores=ledger_scores,
            aggregate_scores=aggregate_scores,
            selected_candidate_ids=selected_ids,
            child_handles=child_handles,
            completed_candidate_ids=tuple(sorted(
                candidate.spec.candidate_id
                for candidate in prepared
                if candidate.spec.completed
            )),
            candidate_stats=candidate_stats,
            runtime_stats=self.telemetry.snapshot(synchronize_cuda=True),
        )

    def _materialize_exact_first_survivors(
        self,
        selected_works: Sequence[CandidateWork],
        prepared_by_id: Mapping[int, PreparedCandidate],
        child_ledgers: Mapping[int, ScoreLedger],
        child_handles: dict[int, int],
    ) -> None:
            for wave in self.wave_planner.plan(selected_works):
                wave_candidates = [
                    prepared_by_id[work.candidate_id]
                    for work in wave.candidates
                ]
                suffix_states = {
                    work.candidate_id: self.arena.allocate(
                        work.candidate_id, work.suffix_token_count
                    )
                    for work in wave.candidates
                }
                self.telemetry.observe_peak("suffix_pages", self.arena.used_pages)
                with self.telemetry.time("verifier"):
                    materialized_scores = self.score_wave(
                        wave, wave_candidates, suffix_states
                    )
                expected_ids = {
                    work.candidate_id for work in wave.candidates
                }
                if set(materialized_scores) != expected_ids:
                    raise ValueError(
                        "exact-first materializer returned a different candidate set"
                    )
                for candidate in wave_candidates:
                    candidate_id = candidate.spec.candidate_id
                    if len(materialized_scores[candidate_id]) != len(
                        candidate.token_delta.new_marker_offsets
                    ):
                        raise ValueError(
                            f"candidate {candidate_id} materialized a different "
                            "marker count"
                        )
                if self.commit_batch is not None:
                    with self.telemetry.time("survivor_commit"):
                        handles = dict(self.commit_batch(
                            wave_candidates, child_ledgers, suffix_states
                        ))
                    if set(handles) != expected_ids:
                        raise ValueError(
                            "exact-first batch commit returned a different "
                            "candidate set"
                        )
                    self._observe_host_memory()
                else:
                    handles = {}
                    with self.telemetry.time("survivor_commit"):
                        for candidate in wave_candidates:
                            candidate_id = candidate.spec.candidate_id
                            handles[candidate_id] = self.commit(
                                candidate,
                                child_ledgers[candidate_id],
                                suffix_states[candidate_id],
                            )
                            self._observe_host_memory()
                for candidate in wave_candidates:
                    candidate_id = candidate.spec.candidate_id
                    suffix_state = suffix_states[candidate_id]
                    handle = handles[candidate_id]
                    child_handles[candidate_id] = handle.handle_id
                    self.telemetry.add(
                        "materialized_suffix_tokens_committed",
                        suffix_state.token_count,
                    )
                    self.telemetry.add(
                        "survivor_suffix_tokens_committed",
                        suffix_state.token_count,
                    )
                    released = self.arena.release(candidate_id)
                    released.payload = None
                self.telemetry.add("verification_waves", 1)
                self.telemetry.add("suffix_tokens_processed", wave.token_count)
                self.telemetry.add(
                    "ancestry_union_segments", len(wave.ancestry_union)
                )

    @staticmethod
    def _shadow_reducer(
        reducer: ReducerSpec, boundary_refinement_width: int
    ) -> ReducerSpec:
        if reducer.kind == "global_topk":
            # Every refined provisional winner can fall below the entire
            # refinement window, so retain the same number of extra states.
            return ReducerSpec.global_topk(
                (reducer.k or 0) + 2 * boundary_refinement_width
            )
        quotas = reducer.quota_by_partition or {}
        return ReducerSpec.partition_topq({
            partition: quota + 2 * boundary_refinement_width
            for partition, quota in quotas.items()
        })

    @staticmethod
    def _cutoff_is_tied(
        states: Sequence[CandidateState], reducer: ReducerSpec
    ) -> bool:
        if reducer.kind == "global_topk":
            ordered = sorted(states, key=lambda state: state.rank_key, reverse=True)
            k = reducer.k or 0
            return 0 < k < len(ordered) and ordered[k - 1].score == ordered[k].score
        for partition, quota in (reducer.quota_by_partition or {}).items():
            ordered = sorted(
                (
                    state for state in states
                    if state.partition_id == partition
                ),
                key=lambda state: state.rank_key,
                reverse=True,
            )
            if (
                0 < quota < len(ordered)
                and ordered[quota - 1].score == ordered[quota].score
            ):
                return True
        return False

    @staticmethod
    def _apply_refined_scores(
        candidate_ids,
        refined_scores,
        prepared_by_id,
        aggregation,
        raw_new_scores,
        aggregate_scores,
        ledger_scores,
        child_ledgers,
    ) -> None:
        for candidate_id in candidate_ids:
            candidate = prepared_by_id[candidate_id]
            scores = tuple(float(value) for value in refined_scores[candidate_id])
            if len(scores) != len(candidate.child_marker_offsets):
                raise ValueError(
                    f"boundary candidate {candidate_id} produced {len(scores)} "
                    f"scores for {len(candidate.child_marker_offsets)} markers"
                )
            score_by_offset = dict(zip(candidate.child_marker_offsets, scores))
            raw_new_scores[candidate_id] = tuple(
                score_by_offset[offset]
                for offset in candidate.token_delta.new_marker_offsets
            )
            ledger = ScoreLedger(
                candidate.child_marker_offsets,
                scores,
                candidate.spec.selection_marker_count,
            )
            aggregate_scores[candidate_id] = ledger.aggregate(aggregation)
            ledger_scores[candidate_id] = tuple(ledger.raw_scores)
            child_ledgers[candidate_id] = ledger

    def _observe_refinement_disagreement(
        self,
        prefix,
        candidate_ids,
        refined_scores,
        prepared_by_id,
        raw_new_scores,
    ) -> None:
        compared = 0
        mismatches = 0
        max_error = 0.0
        for candidate_id in candidate_ids:
            candidate = prepared_by_id[candidate_id]
            score_by_offset = dict(zip(
                candidate.child_marker_offsets,
                (float(value) for value in refined_scores[candidate_id]),
            ))
            exact_new = tuple(
                score_by_offset[offset]
                for offset in candidate.token_delta.new_marker_offsets
            )
            approximate_new = raw_new_scores[candidate_id]
            if len(exact_new) != len(approximate_new):
                raise ValueError(
                    f"candidate {candidate_id} refinement marker count changed"
                )
            for approximate, exact in zip(approximate_new, exact_new):
                error = abs(approximate - exact)
                compared += 1
                mismatches += approximate != exact
                max_error = max(max_error, error)
        self.telemetry.add(f"{prefix}_markers_compared", compared)
        self.telemetry.add(f"{prefix}_marker_mismatches", mismatches)
        self.telemetry.observe_peak(f"{prefix}_marker_abs_error", max_error)

    def _observe_host_memory(self) -> None:
        self.telemetry.observe_peak(
            "host_payload_bytes", self.store.host_payload_bytes
        )
        self.telemetry.observe_peak(
            "pinned_host_bytes", self.store.pinned_host_bytes
        )

    def _prepare(
        self,
        candidates: Sequence[CandidateSpec],
        config_fingerprint: bytes,
    ) -> list[PreparedCandidate]:
        prepared: list[PreparedCandidate] = []
        encoded = (
            self.encode_many([spec.verify_text for spec in candidates])
            if self.encode_many is not None
            else [self.encode(spec.verify_text) for spec in candidates]
        )
        if len(encoded) != len(candidates):
            raise ValueError("batch encoder returned a different candidate count")
        parent_cache: dict[int, tuple[VerifierHandle, tuple[int, ...]]] = {}
        for spec, (child_ids_raw, child_markers_raw) in zip(
            candidates, encoded, strict=True
        ):
            parent = parent_cache.get(spec.parent_handle)
            if parent is None:
                parent = (
                    self.store.get_handle(spec.parent_handle),
                    self.store.materialize_tokens(spec.parent_handle),
                )
                parent_cache[spec.parent_handle] = parent
            parent_handle, parent_ids = parent
            child_ids = tuple(child_ids_raw)
            child_markers = tuple(child_markers_raw)
            parent_ledger = (
                parent_handle.ledger if self.continuation_ledger else ScoreLedger()
            )
            delta = commit_tokens(
                parent_ids,
                parent_ledger,
                child_ids,
                child_markers,
                config_matches=(self.continuation_ledger and (
                    parent_handle.config_fingerprint == config_fingerprint
                )),
            )
            base_ledger = parent_ledger.truncate_markers(
                parent_ledger.count - delta.rollback_marker_count
            )
            visible_selection_markers = min(
                spec.selection_marker_count, len(child_markers)
            )
            if visible_selection_markers != spec.selection_marker_count:
                self.telemetry.add("selection_marker_truncated_candidates", 1)
                self.telemetry.add(
                    "selection_markers_truncated",
                    spec.selection_marker_count - visible_selection_markers,
                )
                spec = replace(
                    spec, selection_marker_count=visible_selection_markers
                )
            prepared.append(PreparedCandidate(
                spec=spec,
                child_ids=child_ids,
                child_marker_offsets=child_markers,
                token_delta=delta,
                base_ledger=base_ledger,
            ))
            self.telemetry.add("full_tokens_requested", len(child_ids))
            self.telemetry.add("historical_tokens_reused", delta.reuse_len)
        return prepared

    def _commit_metadata(
        self,
        candidate: PreparedCandidate,
        ledger: ScoreLedger,
        suffix_state: SuffixState,
    ) -> VerifierHandle:
        return self.store.commit_child(
            candidate.spec.parent_handle,
            candidate.token_delta.suffix_ids,
            ledger,
        )
