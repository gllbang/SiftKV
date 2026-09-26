from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

from .score_ledger import ScoreLedger


@dataclass(frozen=True, slots=True)
class TokenDelta:
    reuse_len: int
    suffix_ids: tuple[int, ...]
    new_marker_offsets: tuple[int, ...]
    rollback_marker_count: int


def longest_common_prefix(left: Sequence[int], right: Sequence[int]) -> int:
    limit = min(len(left), len(right))
    index = 0
    while index < limit and left[index] == right[index]:
        index += 1
    return index


def commit_tokens(
    parent_ids: Sequence[int],
    parent_ledger: ScoreLedger,
    child_ids: Sequence[int],
    child_marker_offsets: Sequence[int],
    *,
    config_matches: bool = True,
) -> TokenDelta:
    if any(offset < 0 or offset >= len(child_ids) for offset in child_marker_offsets):
        raise ValueError("child marker offset is outside token sequence")
    if any(right <= left for left, right in zip(
        child_marker_offsets, child_marker_offsets[1:]
    )):
        raise ValueError("child marker offsets must be strictly increasing")
    reuse_len = longest_common_prefix(parent_ids, child_ids) if config_matches else 0
    kept_parent_markers = 0
    for parent_offset, child_offset in zip(
        parent_ledger.marker_offsets, child_marker_offsets
    ):
        if parent_offset != child_offset or parent_offset >= reuse_len:
            break
        kept_parent_markers += 1

    # Skywork places a reward marker on the last token of each step. The
    # marker for an unfinished trailing step therefore moves when more text is
    # appended even though all old token IDs remain an LCP. If a new child
    # marker lies inside that token LCP, replay from the marker token so its
    # hidden state and reward are available to the suffix scorer.
    if kept_parent_markers < len(child_marker_offsets):
        reuse_len = min(reuse_len, child_marker_offsets[kept_parent_markers])
    return TokenDelta(
        reuse_len=reuse_len,
        suffix_ids=tuple(child_ids[reuse_len:]),
        new_marker_offsets=tuple(child_marker_offsets[kept_parent_markers:]),
        rollback_marker_count=parent_ledger.count - kept_parent_markers,
    )
