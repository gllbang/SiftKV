from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal, Mapping, Sequence


ReducerKind = Literal["global_topk", "partition_topq"]


@dataclass(frozen=True, slots=True)
class CandidateSpec:
    candidate_id: int
    parent_handle: int
    trajectory_text: str
    verify_text: str
    selection_marker_count: int
    completed: bool = False
    partition_id: int | None = None
    requires_scoring: bool = True
    controller_scores: tuple[float, ...] = ()

    def __post_init__(self) -> None:
        if self.candidate_id < 0 or self.parent_handle < 0:
            raise ValueError("candidate_id and parent_handle must be non-negative")
        if self.selection_marker_count < 0:
            raise ValueError("selection_marker_count must be non-negative")


@dataclass(frozen=True, slots=True)
class ReducerSpec:
    kind: ReducerKind
    k: int | None = None
    quota_by_partition: Mapping[int, int] | None = None

    def __post_init__(self) -> None:
        if self.kind == "global_topk":
            if self.k is None or self.k <= 0:
                raise ValueError("global_topk requires k > 0")
            if self.quota_by_partition is not None:
                raise ValueError("global_topk does not accept partition quotas")
        elif self.kind == "partition_topq":
            if self.k is not None:
                raise ValueError("partition_topq does not accept k")
            if not self.quota_by_partition:
                raise ValueError("partition_topq requires non-empty quotas")
            if any(partition < 0 or quota <= 0
                   for partition, quota in self.quota_by_partition.items()):
                raise ValueError("partitions must be non-negative and quotas positive")
        else:
            raise ValueError(f"unsupported reducer kind: {self.kind}")

    @classmethod
    def global_topk(cls, k: int) -> "ReducerSpec":
        return cls(kind="global_topk", k=k)

    @classmethod
    def partition_topq(
        cls, quota_by_partition: Mapping[int, int]
    ) -> "ReducerSpec":
        return cls(kind="partition_topq", quota_by_partition=quota_by_partition)


@dataclass(frozen=True, slots=True)
class ScoreSelectResult:
    raw_new_scores: Mapping[int, Sequence[float]]
    ledger_scores: Mapping[int, Sequence[float]]
    aggregate_scores: Mapping[int, float]
    selected_candidate_ids: Sequence[int]
    child_handles: Mapping[int, int]
    completed_candidate_ids: Sequence[int] = ()
    candidate_stats: Mapping[int, Mapping[str, int]] = field(default_factory=dict)
    runtime_stats: Mapping[str, float | int] = field(default_factory=dict)


_CANDIDATE_ID_RADIX = 65_521


def stable_candidate_id(round_id: int, parent_path_id: int, child_slot: int) -> int:
    """Injectively append a bounded round/child pair to a path integer."""
    if min(round_id, parent_path_id, child_slot) < 0:
        raise ValueError("candidate identity components must be non-negative")
    if round_id >= _CANDIDATE_ID_RADIX or child_slot >= _CANDIDATE_ID_RADIX:
        raise ValueError(
            f"round_id and child_slot must be < {_CANDIDATE_ID_RADIX}"
        )
    return (
        (parent_path_id * _CANDIDATE_ID_RADIX + round_id)
        * _CANDIDATE_ID_RADIX
        + child_slot
    )
