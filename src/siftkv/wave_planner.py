from __future__ import annotations

from dataclasses import dataclass
from itertools import groupby
from typing import Iterable


@dataclass(frozen=True, slots=True)
class CandidateWork:
    candidate_id: int
    parent_handle: int
    parent_path: tuple[int, ...]
    suffix_token_count: int
    suffix_page_count: int
    planning_token_count: int | None = None

    @property
    def token_cost(self) -> int:
        return (
            self.suffix_token_count
            if self.planning_token_count is None
            else self.planning_token_count
        )


@dataclass(frozen=True, slots=True)
class VerificationWave:
    candidates: tuple[CandidateWork, ...]
    token_count: int
    page_count: int
    parent_handles: tuple[int, ...]
    ancestry_union: frozenset[int]


class WavePlanner:
    def __init__(self, token_capacity: int, page_capacity: int):
        if token_capacity <= 0 or page_capacity <= 0:
            raise ValueError("wave capacities must be positive")
        self.token_capacity = token_capacity
        self.page_capacity = page_capacity

    def plan(self, candidates: Iterable[CandidateWork]) -> list[VerificationWave]:
        ordered = sorted(
            candidates,
            key=lambda work: (work.parent_path, work.parent_handle, work.candidate_id),
        )
        groups = [tuple(group) for _, group in groupby(
            ordered, key=lambda work: work.parent_handle
        )]
        waves: list[VerificationWave] = []
        current: list[CandidateWork] = []
        current_tokens = 0
        current_pages = 0
        for group in groups:
            for chunk in self._capacity_chunks(group):
                chunk_tokens = sum(item.token_cost for item in chunk)
                chunk_pages = sum(item.suffix_page_count for item in chunk)
                if current and (
                    current_tokens + chunk_tokens > self.token_capacity
                    or current_pages + chunk_pages > self.page_capacity
                ):
                    waves.append(self._make_wave(current))
                    current = []
                    current_tokens = 0
                    current_pages = 0
                current.extend(chunk)
                current_tokens += chunk_tokens
                current_pages += chunk_pages
        if current:
            waves.append(self._make_wave(current))
        return waves

    def _capacity_chunks(
        self, group: tuple[CandidateWork, ...]
    ) -> list[tuple[CandidateWork, ...]]:
        """Keep a parent group intact when possible and split it only if required."""
        group_tokens = sum(item.token_cost for item in group)
        group_pages = sum(item.suffix_page_count for item in group)
        if group_tokens <= self.token_capacity and group_pages <= self.page_capacity:
            return [group]

        chunks: list[tuple[CandidateWork, ...]] = []
        current: list[CandidateWork] = []
        current_tokens = 0
        current_pages = 0
        for item in group:
            # A candidate cannot be split across waves.  The token limit is a
            # batching target, so emit an oversized candidate by itself when
            # the hard page-backed arena can still hold it.
            if item.suffix_page_count > self.page_capacity:
                raise MemoryError(
                    f"candidate {item.candidate_id} exceeds wave capacity"
                )
            if current and (
                current_tokens + item.token_cost > self.token_capacity
                or current_pages + item.suffix_page_count > self.page_capacity
            ):
                chunks.append(tuple(current))
                current = []
                current_tokens = 0
                current_pages = 0
            current.append(item)
            current_tokens += item.token_cost
            current_pages += item.suffix_page_count
        if current:
            chunks.append(tuple(current))
        return chunks

    @staticmethod
    def _make_wave(candidates: list[CandidateWork]) -> VerificationWave:
        parent_paths: dict[int, tuple[int, ...]] = {}
        for candidate in candidates:
            existing = parent_paths.setdefault(
                candidate.parent_handle, candidate.parent_path
            )
            if existing != candidate.parent_path:
                raise ValueError("one parent handle has inconsistent ancestry")
        return VerificationWave(
            candidates=tuple(candidates),
            token_count=sum(item.suffix_token_count for item in candidates),
            page_count=sum(item.suffix_page_count for item in candidates),
            parent_handles=tuple(parent_paths),
            ancestry_union=frozenset(
                node_id for path in parent_paths.values() for node_id in path
            ),
        )
