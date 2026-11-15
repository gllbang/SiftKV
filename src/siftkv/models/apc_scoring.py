"""Reconstruct step-score trajectories from APC-compatible LAST requests."""

from __future__ import annotations


def score_marker_prefixes(
    trajectories,
    ledger,
    encode_prefixes,
    *,
    batch_size=32,
    token_budget=16384,
):
    """Score each missing token prefix once and preserve candidate ordering.

    Each prefix ends at a reward marker. A causal PRM's score at that marker
    is independent of later tokens, so LAST pooling preserves the step score.
    The callback returns one scalar per prefix, in request order.
    """
    if batch_size <= 0 or token_budget <= 0:
        raise ValueError("APC request batch limits must be positive")
    missing = {}
    marker_count = 0
    for candidates in trajectories:
        for prefixes in candidates:
            for prefix in prefixes:
                if not prefix:
                    raise ValueError("reward-marker prefixes must not be empty")
                marker_count += 1
                if prefix not in ledger:
                    missing.setdefault(prefix, None)

    def encode_batch(batch):
        values = list(encode_prefixes(batch))
        if len(values) != len(batch):
            raise RuntimeError("LAST pooling returned a different request count")
        ledger.update(zip(batch, (float(value) for value in values)))

    batch = []
    token_count = 0
    for prefix in missing:
        if len(prefix) > token_budget:
            raise ValueError("reward-marker prefix exceeds the APC token budget")
        if batch and (
            len(batch) >= batch_size
            or token_count + len(prefix) > token_budget
        ):
            encode_batch(batch)
            batch = []
            token_count = 0
        batch.append(prefix)
        token_count += len(prefix)
    if batch:
        encode_batch(batch)

    scores = [
        [[ledger[prefix] for prefix in prefixes] for prefixes in candidates]
        for candidates in trajectories
    ]
    stats = {
        "apc_markers_requested": marker_count,
        "apc_ledger_hits": marker_count - len(missing),
        "apc_unique_marker_requests": len(missing),
        "apc_request_token_work": sum(len(prefix) for prefix in missing),
    }
    return scores, stats
