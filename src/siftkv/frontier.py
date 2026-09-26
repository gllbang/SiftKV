from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

from .protocol import ReducerSpec


BOUNDARY_REFINEMENT_WIDTH = 4


@dataclass(frozen=True, slots=True)
class CandidateState:
    candidate_id: int
    score: float
    parent_handle: int
    suffix_state: object | None = None
    partition_id: int | None = None
    completed: bool = False

    @property
    def rank_key(self) -> tuple[float, int]:
        return (self.score, self.candidate_id)


class SelectionFrontier:
    """Exact mergeable reducer whose items own provisional suffix state."""

    def __init__(self, reducer: ReducerSpec):
        self.reducer = reducer
        self._states: dict[int, CandidateState] = {}

    def update(
        self, scored: Iterable[CandidateState]
    ) -> tuple[list[CandidateState], list[CandidateState]]:
        before = dict(self._states)
        combined = dict(before)
        completed: list[CandidateState] = []
        for state in scored:
            if state.candidate_id in combined:
                raise ValueError(f"duplicate candidate id {state.candidate_id}")
            if state.completed:
                completed.append(state)
            else:
                combined[state.candidate_id] = state

        retained_ids = self._select_ids(combined.values())
        self._states = {candidate_id: combined[candidate_id]
                        for candidate_id in retained_ids}
        evicted = [
            state for candidate_id, state in combined.items()
            if candidate_id not in retained_ids
        ] + completed
        return self.states(), sorted(evicted, key=lambda state: state.candidate_id)

    def _select_ids(self, states: Iterable[CandidateState]) -> set[int]:
        states = list(states)
        if self.reducer.kind == "global_topk":
            selected = sorted(states, key=lambda state: state.rank_key, reverse=True)
            return {state.candidate_id for state in selected[: self.reducer.k]}

        selected_ids: set[int] = set()
        quotas = self.reducer.quota_by_partition or {}
        for partition, quota in quotas.items():
            partition_states = [
                state for state in states if state.partition_id == partition
            ]
            partition_states.sort(key=lambda state: state.rank_key, reverse=True)
            selected_ids.update(
                state.candidate_id for state in partition_states[:quota]
            )
        unknown = {
            state.partition_id for state in states
            if state.partition_id not in quotas
        }
        if unknown:
            raise ValueError(f"candidate partitions missing quotas: {sorted(unknown)}")
        return selected_ids

    def states(self) -> list[CandidateState]:
        return sorted(self._states.values(), key=lambda state: state.rank_key,
                      reverse=True)

    def selected_ids(self) -> list[int]:
        return [state.candidate_id for state in self.states()]

    def __len__(self) -> int:
        return len(self._states)


def boundary_candidate_ids(
    states: Iterable[CandidateState],
    reducer: ReducerSpec,
    width: int = BOUNDARY_REFINEMENT_WIDTH,
) -> tuple[int, ...]:
    """Return an exact-refinement window around each provisional cutoff."""
    if width <= 0:
        raise ValueError("boundary refinement width must be positive")
    states = list(states)
    if reducer.kind == "global_topk":
        ordered = sorted(states, key=lambda state: state.rank_key, reverse=True)
        k = reducer.k or 0
        return tuple(
            state.candidate_id
            for state in ordered[max(0, k - width):k + width]
        )

    result = []
    for partition, quota in sorted(
        (reducer.quota_by_partition or {}).items()
    ):
        ordered = sorted(
            (state for state in states if state.partition_id == partition),
            key=lambda state: state.rank_key,
            reverse=True,
        )
        result.extend(
            state.candidate_id
            for state in ordered[
                max(0, quota - width):quota + width
            ]
        )
    return tuple(result)
