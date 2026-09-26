from __future__ import annotations

from dataclasses import dataclass
from math import ceil


@dataclass(slots=True)
class SuffixState:
    candidate_id: int
    token_count: int
    page_ids: tuple[int, ...]
    payload: object | None = None
    ready_event: object | None = None
    release_event: object | None = None
    prior_page_events: tuple[object, ...] = ()


class SuffixArena:
    """Deterministic page ownership used by the worker's GPU allocator."""

    def __init__(self, capacity_pages: int, block_size: int = 16):
        if capacity_pages <= 0 or block_size <= 0:
            raise ValueError("arena capacity and block size must be positive")
        self.capacity_pages = capacity_pages
        self.block_size = block_size
        self._free = list(reversed(range(capacity_pages)))
        self._states: dict[int, SuffixState] = {}
        self._page_events: dict[int, object] = {}
        self.peak_pages = 0

    def pages_for(self, token_count: int) -> int:
        if token_count < 0:
            raise ValueError("token_count must be non-negative")
        return ceil(token_count / self.block_size)

    def allocate(self, candidate_id: int, token_count: int) -> SuffixState:
        if candidate_id in self._states:
            raise ValueError(f"candidate {candidate_id} already owns pages")
        page_count = self.pages_for(token_count)
        if page_count > len(self._free):
            raise MemoryError(
                f"suffix arena requires {page_count} pages, {len(self._free)} free"
            )
        page_ids = tuple(self._free.pop() for _ in range(page_count))
        prior_events = tuple(dict.fromkeys(
            self._page_events.pop(page_id)
            for page_id in page_ids
            if page_id in self._page_events
        ))
        state = SuffixState(
            candidate_id,
            token_count,
            page_ids,
            prior_page_events=prior_events,
        )
        self._states[candidate_id] = state
        self.peak_pages = max(self.peak_pages, self.used_pages)
        return state

    def release(self, candidate_id: int) -> SuffixState:
        state = self._states.pop(candidate_id)
        if state.release_event is not None:
            for page_id in state.page_ids:
                self._page_events[page_id] = state.release_event
        self._free.extend(reversed(state.page_ids))
        return state

    def get(self, candidate_id: int) -> SuffixState:
        return self._states[candidate_id]

    @property
    def used_pages(self) -> int:
        return self.capacity_pages - len(self._free)

    @property
    def owner_ids(self) -> set[int]:
        return set(self._states)
