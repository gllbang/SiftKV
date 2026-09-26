#!/usr/bin/env python
"""Evaluate predeclared Top-1 and Pass@k metrics from formal E2E artifacts."""

from __future__ import annotations

import argparse
import json
import math
import os
import signal
import statistics
from collections import defaultdict
from collections.abc import Callable, Sequence
from pathlib import Path


AnswerExtractor = Callable[[str, str], str]
AnswerComparator = Callable[[str, str], bool]
DECLARED_PASS_K = (1, 4, 16, 32, 64)


def aggregate_reward(scores: Sequence[float], strategy: str) -> float:
    if not scores:
        return float("-inf")
    values = [float(value) for value in scores]
    if strategy == "last":
        return values[-1]
    if strategy == "min":
        return min(values)
    if strategy == "prod":
        return math.prod(values)
    if strategy == "mean":
        return statistics.fmean(values)
    raise ValueError(f"unknown reward aggregation strategy: {strategy}")


def rank_candidates(
    completions: Sequence[str],
    score_sequences: Sequence[Sequence[float]],
    strategy: str,
) -> list[int]:
    if len(completions) != len(score_sequences):
        raise ValueError("completion and reward counts differ")
    if not completions:
        raise ValueError("cannot evaluate an empty candidate set")
    return sorted(
        range(len(completions)),
        key=lambda index: (-aggregate_reward(score_sequences[index], strategy), index),
    )


def declared_pass_ks(n: int, available: int) -> list[int]:
    if n <= 0 or available <= 0:
        raise ValueError("n and available candidates must be positive")
    return sorted({value for value in (*DECLARED_PASS_K, n) if value <= n and value <= available})


def evaluate_search_result(
    results: dict,
    *,
    reference_answer: str,
    n: int,
    aggregation: str,
    data_name: str,
    extract_answer: AnswerExtractor,
    answers_equal: AnswerComparator,
) -> dict:
    completions_batch = results.get("completions")
    scores_batch = results.get("scores")
    if not isinstance(completions_batch, list) or len(completions_batch) != 1:
        raise ValueError("formal accuracy evaluation requires batch_size=1 completions")
    if not isinstance(scores_batch, list) or len(scores_batch) != 1:
        raise ValueError("formal accuracy evaluation requires batch_size=1 rewards")
    completions = completions_batch[0]
    scores = scores_batch[0]
    ranking = rank_candidates(completions, scores, aggregation)
    extracted = [extract_answer(completions[index], data_name) for index in ranking]
    correct = [answers_equal(answer, str(reference_answer)) for answer in extracted]
    pass_k = {
        str(k): any(correct[:k])
        for k in declared_pass_ks(n, len(completions))
    }
    return {
        "candidate_count": len(completions),
        "ranking": ranking,
        "top1_candidate_index": ranking[0],
        "top1_answer": extracted[0],
        "top1_correct": correct[0],
        "pass_at_k": pass_k,
    }


def dataset_name(payload: dict) -> str:
    problem_id = str(payload.get("problem", {}).get("id") or "")
    if ":" in problem_id:
        return problem_id.split(":", 1)[0]
    source = Path(str(payload.get("problem", {}).get("source") or "unknown"))
    return source.stem


def evaluate_payload(
    payload: dict,
    *,
    extract_answer: AnswerExtractor,
    answers_equal: AnswerComparator,
    data_name: str = "math",
) -> list[dict]:
    if payload.get("batch_size", 1) != 1:
        raise ValueError("formal accuracy artifacts must use batch_size=1")
    reference_answer = payload.get("problem", {}).get("answer")
    if reference_answer is None:
        raise ValueError("artifact is missing the reference answer")
    records = []
    for run in payload.get("runs", []):
        evaluation = evaluate_search_result(
            run["results"],
            reference_answer=str(reference_answer),
            n=int(payload["n"]),
            aggregation=payload.get("agg_strategy", "last"),
            data_name=data_name,
            extract_answer=extract_answer,
            answers_equal=answers_equal,
        )
        records.append({
            "config_hash": payload.get("config_hash"),
            "comparison_config_hash": payload.get("comparison_config_hash"),
            "dataset": dataset_name(payload),
            "problem_id": payload.get("problem", {}).get("id"),
            "mode": payload["mode"],
            "n": payload["n"],
            "seed": payload["seed"],
            "repeat": run["repeat"],
            "aggregation": payload.get("agg_strategy", "last"),
            **evaluation,
        })
    return records


def summarize_records(records: Sequence[dict]) -> list[dict]:
    groups: dict[tuple, list[dict]] = defaultdict(list)
    for record in records:
        groups[(record["dataset"], record["mode"], record["n"])].append(record)
    summaries = []
    for (dataset, mode, n), values in sorted(groups.items()):
        pass_ks = sorted({key for value in values for key in value["pass_at_k"]}, key=int)
        summaries.append({
            "dataset": dataset,
            "mode": mode,
            "n": n,
            "sample_count": len(values),
            "top1_accuracy": statistics.fmean(
                float(value["top1_correct"]) for value in values
            ),
            "pass_at_k": {
                key: statistics.fmean(
                    float(value["pass_at_k"][key])
                    for value in values
                    if key in value["pass_at_k"]
                )
                for key in pass_ks
            },
        })
    return summaries


def load_math_helpers() -> tuple[AnswerExtractor, AnswerComparator]:
    from siftkv.evaluation.grader import math_equal
    from siftkv.evaluation.parser import extract_answer

    def bounded_math_equal(prediction: str, reference: str) -> bool:
        """Keep one pathological symbolic answer from blocking all aggregation."""
        previous_handler = signal.getsignal(signal.SIGALRM)

        def raise_timeout(_signum, _frame):
            raise TimeoutError("math equivalence check exceeded 3 seconds")

        signal.signal(signal.SIGALRM, raise_timeout)
        signal.setitimer(signal.ITIMER_REAL, 3.0)
        try:
            return bool(math_equal(prediction, reference))
        except TimeoutError:
            return False
        finally:
            signal.setitimer(signal.ITIMER_REAL, 0.0)
            signal.signal(signal.SIGALRM, previous_handler)

    return extract_answer, bounded_math_equal


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("artifacts", nargs="*", type=Path)
    parser.add_argument(
        "--artifact-list",
        type=Path,
        help="newline-delimited artifact paths, used for large final manifests",
    )
    parser.add_argument("--data-name", default="math")
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    artifact_paths = list(args.artifacts)
    if args.artifact_list:
        artifact_paths.extend(
            (
                Path(line)
                if Path(line).is_absolute()
                else args.artifact_list.parent / line
            )
            for line in args.artifact_list.read_text().splitlines()
            if line.strip()
        )
    if not artifact_paths:
        raise ValueError("at least one artifact is required")
    extract_answer, answers_equal = load_math_helpers()
    records = []
    for path in artifact_paths:
        records.extend(evaluate_payload(
            json.loads(path.read_text()),
            extract_answer=extract_answer,
            answers_equal=answers_equal,
            data_name=args.data_name,
        ))
    result = {
        "schema_version": 1,
        "selection_rule": "highest_predeclared_prm_aggregate_stable_candidate_index",
        "declared_pass_k": list(DECLARED_PASS_K) + ["n"],
        "source_snapshot_hash": os.environ.get("SIFTKV_SOURCE_SNAPSHOT_HASH"),
        "records": records,
        "summary": summarize_records(records),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({"records": len(records), "groups": len(result["summary"])}))


if __name__ == "__main__":
    main()
