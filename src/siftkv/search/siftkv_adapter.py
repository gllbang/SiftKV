from __future__ import annotations

from collections import defaultdict
from dataclasses import replace
import time
from typing import Mapping, Protocol, Sequence

from siftkv.frontier import (
    CandidateState,
    SelectionFrontier,
    boundary_candidate_ids,
)
from siftkv.protocol import (
    CandidateSpec,
    ReducerSpec,
    ScoreSelectResult,
    stable_candidate_id,
)

from .beam import Beam


class SiftKVVerifier(Protocol):
    def init_context(self, problem_id: int, question: str) -> int: ...
    def score_select(
        self,
        candidates: Sequence[CandidateSpec],
        reducer: ReducerSpec,
        aggregation: str,
    ) -> ScoreSelectResult: ...
    def release_search(self, problem_id: int) -> None: ...


def score_candidates_for_search(
    verifier,
    beams: Sequence[Beam],
    candidates: Sequence[CandidateSpec],
    reducer: ReducerSpec,
    aggregation: str,
) -> ScoreSelectResult:
    """Keep generic LMCache materialization independent of search selection."""
    if getattr(verifier, "selection_conditioned", True):
        return verifier.score_select(candidates, reducer, aggregation)

    result = verifier.score_candidates(candidates, aggregation)
    candidate_ids = {candidate.candidate_id for candidate in candidates}
    if set(result.aggregate_scores) != candidate_ids:
        raise AssertionError("generic cache did not score every candidate")
    materialized_ids = set(result.child_handles)
    if materialized_ids != set(result.selected_candidate_ids):
        raise AssertionError("generic cache must return every materialized live candidate")

    selected_ids = select_candidate_ids(beams, result.aggregate_scores, reducer)
    selected_set = set(selected_ids)
    loser_handles = [
        handle_id for candidate_id, handle_id in result.child_handles.items()
        if candidate_id not in selected_set
    ]
    runtime_stats = verifier.release_handles(loser_handles)
    return replace(
        result,
        selected_candidate_ids=selected_ids,
        child_handles={
            candidate_id: handle_id
            for candidate_id, handle_id in result.child_handles.items()
            if candidate_id in selected_set
        },
        runtime_stats=runtime_stats,
    )


def logical_marker_count(text: str, step_token: str = "\n\n") -> int:
    if not text:
        return 0
    return text.count(step_token) + (0 if text.endswith(step_token) else 1)


def initialize_verifier_handles(
    beams: Sequence[Beam], verifier: SiftKVVerifier, problem_id: int
) -> None:
    if not beams:
        return
    root_handle = verifier.init_context(problem_id, beams[0].prompt)
    for beam in beams:
        beam.verifier_handle = root_handle
        beam.path_id = 0
        beam.candidate_id = None


def assign_candidate_ids(beams: Sequence[Beam], round_id: int) -> None:
    """Assign schedule-independent identities before candidate generation."""
    slots_by_parent: dict[int, int] = defaultdict(int)
    for beam in beams:
        slot = slots_by_parent[beam.path_id]
        slots_by_parent[beam.path_id] += 1
        beam.candidate_id = stable_candidate_id(round_id, beam.path_id, slot)


def candidate_sampling_seed(base_seed: int, candidate_id: int) -> int:
    return (int(base_seed) + int(candidate_id)) % (2**32)


def build_round_candidate_trace(
    beams: Sequence[Beam],
    parent_paths: Mapping[int, int],
    aggregate_scores: Mapping[int, float],
    tokenizer,
) -> list[dict]:
    return [{
        "candidate_id": beam.candidate_id,
        "parent_path_id": parent_paths[beam.candidate_id],
        "text": beam.current_text,
        "token_ids": tokenizer.encode(beam.current_text),
        "completed": beam.completed,
        "stop_reasons": beam.stop_reasons,
        "finish_reasons": beam.finish_reasons,
        "future_texts": beam.future_texts,
        "completion_tokens": beam.completion_tokens,
        "verifier_work": beam.verifier_work,
        "marker_scores": [float(score) for score in beam.all_scores],
        "aggregate_score": float(aggregate_scores[beam.candidate_id]),
    } for beam in beams]


def build_candidate_specs(
    beams: Sequence[Beam], round_id: int, *, final_round: bool = False
) -> list[CandidateSpec]:
    specs: list[CandidateSpec] = []
    for beam in beams:
        if beam.verifier_handle is None:
            raise ValueError("active beam has no verifier continuation")
        if beam.candidate_id is None:
            raise ValueError("candidate identity must be assigned before scoring")
        candidate_id = beam.candidate_id
        verify_text = beam.current_text
        if beam.future_texts and beam.future_texts[0][1]:
            verify_text += beam.future_texts[0][0]
        logical_markers = logical_marker_count(beam.current_text)
        if beam.completed:
            # Math-Shepherd emits an implicit terminal marker even when the
            # generator completes with an empty visible step. The runtime
            # clamps this cursor for adapters that emit no such marker.
            logical_markers = max(logical_markers, round_id + 1)
        selection_markers = (
            logical_markers if final_round
            else min(logical_markers, round_id + 1)
        )
        specs.append(CandidateSpec(
            candidate_id=candidate_id,
            parent_handle=beam.verifier_handle,
            trajectory_text=beam.current_text,
            verify_text=verify_text,
            selection_marker_count=selection_markers,
            completed=beam.completed,
            partition_id=beam.partition_id,
            requires_scoring=(
                final_round or len(beam.all_scores) < round_id + 1
            ),
            controller_scores=tuple(float(score) for score in beam.all_scores),
        ))
    return specs


def reducer_for_search(
    approach: str,
    n: int,
    beam_width: int,
    beams: Sequence[Beam],
) -> ReducerSpec:
    if approach == "dvts":
        quotas = {
            beam.partition_id: 1 for beam in beams
            if beam.partition_id is not None
        }
        if not quotas:
            raise ValueError("DVTS beams require stable partition IDs")
        return ReducerSpec.partition_topq(quotas)
    if approach in {"beam_search", "dynamic_branching", "vg_search"}:
        return ReducerSpec.global_topk(n // beam_width)
    raise ValueError(f"SiftKV does not support search approach {approach}")


def select_candidate_ids(
    beams: Sequence[Beam],
    aggregate_scores: Mapping[int, float],
    reducer: ReducerSpec,
) -> list[int]:
    """Apply the same deterministic score and candidate-ID ordering everywhere."""
    by_candidate_id = {
        beam.candidate_id: beam for beam in beams if beam.candidate_id is not None
    }
    if set(aggregate_scores) != set(by_candidate_id):
        raise AssertionError("selection requires every candidate score")

    frontier = SelectionFrontier(reducer)
    frontier.update(CandidateState(
        candidate_id=candidate_id,
        score=aggregate_scores[candidate_id],
        parent_handle=beam.verifier_handle or 0,
        partition_id=beam.partition_id,
        completed=beam.completed,
    ) for candidate_id, beam in by_candidate_id.items())
    return frontier.selected_ids()


def native_boundary_refinement(
    verifier,
    beams: Sequence[Beam],
    aggregate_score_by_id: Mapping[int, float],
    reducer: ReducerSpec,
    aggregation: str,
    marker_limit: int,
) -> tuple[dict[int, float], float]:
    """Canonicalize the cutoff using the public native verifier path.

    Both FastTTS and SiftKV apply this same cutoff-window decision rule. It is
    intentionally a direct rescore, not a score tolerance or quantization.
    """
    from search.utils import aggregate_scores

    eligible = [
        beam for beam in beams
        if not beam.completed and beam.candidate_id is not None
    ]
    by_id = {beam.candidate_id: beam for beam in eligible}
    states = [
        CandidateState(
            candidate_id=candidate_id,
            score=float(aggregate_score_by_id[candidate_id]),
            parent_handle=beam.verifier_handle or 0,
            partition_id=beam.partition_id,
        )
        for candidate_id, beam in by_id.items()
    ]
    boundary_ids = boundary_candidate_ids(states, reducer)
    if not boundary_ids:
        return dict(aggregate_score_by_id), 0.0

    boundary_beams = [by_id[candidate_id] for candidate_id in boundary_ids]
    prompts = [beam.prompt for beam in boundary_beams]
    completions = []
    for beam in boundary_beams:
        verify_text = beam.current_text
        if beam.future_texts and beam.future_texts[0][1]:
            verify_text += beam.future_texts[0][0]
        completions.append([verify_text])

    started = time.perf_counter()
    score_exact = getattr(verifier, "score_exact", None)
    if score_exact is None:
        score_exact = verifier.score
    refined = score_exact(prompts, completions)
    elapsed = time.perf_counter() - started
    updated = dict(aggregate_score_by_id)
    for beam, output in zip(boundary_beams, refined):
        beam.all_scores = list(output[0])
        updated[beam.candidate_id] = aggregate_scores(
            beam.all_scores[:marker_limit], aggregation
        )
    return updated, elapsed


def apply_score_select_result(
    beams: Sequence[Beam],
    result: ScoreSelectResult,
    reducer: ReducerSpec,
) -> None:
    by_candidate_id = {
        beam.candidate_id: beam for beam in beams if beam.candidate_id is not None
    }
    if set(result.aggregate_scores) != set(by_candidate_id):
        raise AssertionError("verifier did not return every candidate score")

    expected_ids = select_candidate_ids(beams, result.aggregate_scores, reducer)
    if list(result.selected_candidate_ids) != expected_ids:
        raise AssertionError(
            f"worker selection {result.selected_candidate_ids} != controller "
            f"selection {expected_ids}"
        )

    selected_ids = set(result.selected_candidate_ids)
    completed_ids = set(result.completed_candidate_ids)
    for candidate_id, beam in by_candidate_id.items():
        beam.all_scores = list(result.ledger_scores[candidate_id])
        beam.verifier_work = dict(result.candidate_stats.get(candidate_id, {}))
        beam.best_scores = result.aggregate_scores[candidate_id]
        if candidate_id in selected_ids:
            beam.verifier_handle = result.child_handles[candidate_id]
            beam.path_id = candidate_id
            beam.pruned = False
        else:
            beam.verifier_handle = None
            beam.pruned = True
        if candidate_id in completed_ids:
            beam.completed = True
