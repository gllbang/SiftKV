from __future__ import annotations

from dataclasses import dataclass
from math import prod
from typing import Iterable, Literal, Sequence


Aggregation = Literal["last", "min", "max", "sum", "mean", "prod", "product"]


@dataclass(frozen=True, slots=True)
class ScoreLedger:
    marker_offsets: tuple[int, ...] = ()
    raw_scores: tuple[float, ...] = ()
    logical_marker_cursor: int = 0

    def __post_init__(self) -> None:
        if len(self.marker_offsets) != len(self.raw_scores):
            raise ValueError("marker offsets and scores must have equal length")
        if any(right <= left for left, right in zip(
            self.marker_offsets, self.marker_offsets[1:]
        )):
            raise ValueError("marker offsets must be strictly increasing")
        if not 0 <= self.logical_marker_cursor <= len(self.raw_scores):
            raise ValueError("logical marker cursor is outside the ledger")

    @property
    def count(self) -> int:
        return len(self.raw_scores)

    def append(
        self,
        marker_offsets: Iterable[int],
        raw_scores: Iterable[float],
        *,
        logical_marker_cursor: int | None = None,
    ) -> "ScoreLedger":
        offsets = tuple(marker_offsets)
        scores = tuple(float(score) for score in raw_scores)
        if len(offsets) != len(scores):
            raise ValueError("marker offsets and scores must have equal length")
        if offsets and self.marker_offsets and offsets[0] <= self.marker_offsets[-1]:
            raise ValueError("new markers must follow committed markers")
        cursor = (
            self.logical_marker_cursor
            if logical_marker_cursor is None
            else logical_marker_cursor
        )
        return ScoreLedger(
            self.marker_offsets + offsets,
            self.raw_scores + scores,
            cursor,
        )

    def rollback(self, token_count: int) -> "ScoreLedger":
        if token_count < 0:
            raise ValueError("token_count must be non-negative")
        keep = 0
        while keep < self.count and self.marker_offsets[keep] < token_count:
            keep += 1
        return self.truncate_markers(keep)

    def truncate_markers(self, marker_count: int) -> "ScoreLedger":
        if not 0 <= marker_count <= self.count:
            raise ValueError("marker_count is outside the ledger")
        return ScoreLedger(
            self.marker_offsets[:marker_count],
            self.raw_scores[:marker_count],
            min(self.logical_marker_cursor, marker_count),
        )

    def advance_cursor(self, marker_count: int) -> "ScoreLedger":
        if not self.logical_marker_cursor <= marker_count <= self.count:
            raise ValueError("cursor cannot move backward or beyond verified markers")
        return ScoreLedger(self.marker_offsets, self.raw_scores, marker_count)

    def consumed_scores(self, marker_count: int | None = None) -> Sequence[float]:
        cursor = self.logical_marker_cursor if marker_count is None else marker_count
        if not 0 <= cursor <= self.count:
            raise ValueError("marker_count is outside the ledger")
        return self.raw_scores[:cursor]

    def aggregate(
        self, strategy: Aggregation = "last", marker_count: int | None = None
    ) -> float:
        scores = self.consumed_scores(marker_count)
        if not scores:
            return 0.0
        if strategy == "last":
            return scores[-1]
        if strategy == "min":
            return min(scores)
        if strategy == "max":
            return max(scores)
        if strategy == "sum":
            return float(sum(scores))
        if strategy == "mean":
            return float(sum(scores) / len(scores))
        if strategy in ("prod", "product"):
            return float(prod(scores))
        raise ValueError(f"unknown aggregation strategy: {strategy}")
