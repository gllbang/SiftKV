#!/usr/bin/env python
"""Produce the predeclared E2E statistics from immutable manifest artifacts."""

from __future__ import annotations

import argparse
import json
import math
import random
import statistics
from collections import defaultdict
from collections.abc import Iterable, Sequence
from pathlib import Path

from siftkv.benchmarks.benchmark_metadata import percentile
from siftkv.benchmarks.experiment_manifest import verify_manifest
from siftkv.benchmarks.run_experiment_manifest import (
    pairing_hash,
    validate_resource_outcome,
    validate_task_output,
)


def _one_problem_values(
    value: object,
    name: str,
    *,
    allow_zero: bool = False,
) -> list[float]:
    if not isinstance(value, list) or len(value) != 1 or not isinstance(value[0], list):
        raise ValueError(f"{name} must contain exactly one problem-level list")
    values = [float(item) for item in value[0]]
    minimum_invalid = (lambda item: item < 0) if allow_zero else (lambda item: item <= 0)
    if (
        not values
        or any(not math.isfinite(item) or minimum_invalid(item) for item in values)
        or (allow_zero and not any(item > 0 for item in values))
    ):
        requirement = (
            "finite non-negative values with at least one positive value"
            if allow_zero
            else "finite positive values"
        )
        raise ValueError(f"{name} must contain {requirement}")
    return values


def extract_e2e_record(task: dict, payload: dict) -> dict:
    runs = payload.get("runs", [])
    if len(runs) != 1:
        raise ValueError("formal manifest leaves must contain exactly one measured run")
    run = runs[0]
    results = run.get("results", {})
    effective_tokens = _one_problem_values(
        results.get("effective_num_tokens"),
        "effective_num_tokens",
        allow_zero=True,
    )
    completion_times = _one_problem_values(
        results.get("completion_time"), "completion_time"
    )
    if len(effective_tokens) != len(completion_times):
        raise ValueError("effective token and completion-time counts differ")
    search_wall_s = float(run.get("search_wall_s", 0))
    verifier_s = float(results.get("total_verifier_latency_s", 0))
    generator_s = float(results.get("total_generator_latency_s", 0))
    if any(not math.isfinite(value) or value <= 0 for value in (
        search_wall_s, verifier_s, generator_s
    )):
        raise ValueError("formal E2E latencies must be finite and positive")
    config = task["config"]
    return {
        "task_id": task["task_id"],
        "pairing_hash": pairing_hash(task),
        "groups": task["groups"],
        "dataset": config["dataset"],
        "problem_id": config["problem_id"],
        "mode": config["mode"],
        "approach": config["approach"],
        "model_regime": config["model_regime"],
        "n": config["n"],
        "seed": config["seed"],
        "search_wall_s": search_wall_s,
        "verifier_latency_s": verifier_s,
        "generator_latency_s": generator_s,
        "completion_latency_s": statistics.fmean(completion_times),
        "precise_goodput": sum(effective_tokens) / sum(completion_times),
        "effective_tokens": sum(effective_tokens),
        "completion_time_sum_s": sum(completion_times),
    }


def paired_bootstrap_ci(
    ratios: Sequence[float], *, samples: int, seed: int
) -> tuple[float, float]:
    if not ratios or samples <= 0:
        raise ValueError("paired bootstrap requires values and positive samples")
    generator = random.Random(seed)
    estimates = [
        statistics.median(generator.choices(ratios, k=len(ratios)))
        for _ in range(samples)
    ]
    return percentile(estimates, 0.025), percentile(estimates, 0.975)


def paired_wilcoxon(left: Sequence[float], right: Sequence[float]) -> float:
    if len(left) != len(right) or not left:
        raise ValueError("Wilcoxon requires non-empty paired samples")
    differences = [a - b for a, b in zip(left, right, strict=True)]
    if all(value == 0 for value in differences):
        return 1.0
    from scipy.stats import wilcoxon

    return float(wilcoxon(left, right, zero_method="pratt").pvalue)


def holm_adjust(p_values: Sequence[float]) -> list[float]:
    count = len(p_values)
    ordered = sorted(enumerate(float(value) for value in p_values), key=lambda x: x[1])
    adjusted = [0.0] * count
    running = 0.0
    for rank, (index, value) in enumerate(ordered):
        running = max(running, min(1.0, (count - rank) * value))
        adjusted[index] = running
    return adjusted


def compare_records(
    records: Sequence[dict],
    *,
    reference_mode: str = "baseline",
    candidate_mode: str = "siftkv",
    bootstrap_samples: int = 10_000,
    seed: int = 2026,
) -> list[dict]:
    paired: dict[str, dict[str, dict]] = defaultdict(dict)
    for record in records:
        paired[record["pairing_hash"]][record["mode"]] = record
    metric_names = (
        "search_wall_s",
        "verifier_latency_s",
        "completion_latency_s",
        "precise_goodput",
    )
    groups: dict[tuple, list[tuple[dict, dict]]] = defaultdict(list)
    for modes in paired.values():
        if reference_mode not in modes or candidate_mode not in modes:
            continue
        reference = modes[reference_mode]
        candidate = modes[candidate_mode]
        key = (
            reference["dataset"], reference["approach"],
            reference["model_regime"], reference["n"],
        )
        groups[key].append((reference, candidate))

    summaries = []
    for group_index, (key, pairs) in enumerate(sorted(groups.items())):
        problem_pairs: dict[str, list[tuple[dict, dict]]] = defaultdict(list)
        for reference, candidate in pairs:
            problem_pairs[reference["problem_id"]].append((reference, candidate))
        metric_summaries = {}
        for metric_index, metric in enumerate(metric_names):
            left = [
                statistics.fmean(pair[0][metric] for pair in problem_values)
                for problem_values in problem_pairs.values()
            ]
            right = [
                statistics.fmean(pair[1][metric] for pair in problem_values)
                for problem_values in problem_pairs.values()
            ]
            if metric == "precise_goodput":
                ratios = [b / a for a, b in zip(left, right, strict=True)]
                reference_goodput = sum(
                    pair[0]["effective_tokens"] for pair in pairs
                ) / sum(pair[0]["completion_time_sum_s"] for pair in pairs)
                candidate_goodput = sum(
                    pair[1]["effective_tokens"] for pair in pairs
                ) / sum(pair[1]["completion_time_sum_s"] for pair in pairs)
                ratio_of_sums = candidate_goodput / reference_goodput
            else:
                ratios = [a / b for a, b in zip(left, right, strict=True)]
                ratio_of_sums = sum(left) / sum(right)
            ci_low, ci_high = paired_bootstrap_ci(
                ratios,
                samples=bootstrap_samples,
                seed=seed + group_index * len(metric_names) + metric_index,
            )
            metric_summaries[metric] = {
                "ratio_of_sums": ratio_of_sums,
                "problem_speedup_median": statistics.median(ratios),
                "problem_speedup_p95": percentile(ratios, 0.95),
                "paired_bootstrap_median_ci95": [ci_low, ci_high],
                "wilcoxon_p": paired_wilcoxon(left, right),
            }
        summaries.append({
            "dataset": key[0],
            "approach": key[1],
            "model_regime": key[2],
            "n": key[3],
            "reference_mode": reference_mode,
            "candidate_mode": candidate_mode,
            "pair_count": len(problem_pairs),
            "seed_pair_count": len(pairs),
            "metrics": metric_summaries,
        })

    for metric in metric_names:
        adjusted = holm_adjust([
            summary["metrics"][metric]["wilcoxon_p"] for summary in summaries
        ])
        for summary, value in zip(summaries, adjusted, strict=True):
            summary["metrics"][metric]["holm_adjusted_p"] = value
    return summaries


def load_records(
    manifest: dict,
    results_dir: Path,
    *,
    excluded_problems: Iterable[tuple[str, int]] = (),
) -> tuple[list[dict], list[dict]]:
    excluded = set(excluded_problems)
    status = json.loads((results_dir / "status.json").read_text())
    records = []
    resource_outcomes = []
    for task in manifest["tasks"]:
        if task["config"]["kind"] != "e2e":
            continue
        problem = (task["config"]["dataset"], task["config"]["problem_index"])
        if problem in excluded:
            continue
        entry = status.get("tasks", {}).get(task["task_id"], {})
        state = entry.get("state")
        if state not in {"succeeded", "resource_exhausted"}:
            raise ValueError(f"task is not successful: {task['task_id']}")
        task_with_source = {
            **task,
            "source_snapshot_hash": manifest["source_snapshot"]["sha256"],
        }
        output = results_dir / "artifacts" / f"{task['task_id']}.json"
        if state == "resource_exhausted":
            outcome = validate_resource_outcome(
                task_with_source, output, entry.get("physical_gpu")
            )
            resource_outcomes.append({
                **outcome,
                "groups": task["groups"],
                "purposes": task["purposes"],
                "config": task["config"],
            })
        else:
            payload = validate_task_output(
                task_with_source, output, entry.get("physical_gpu")
            )
            records.append(extract_e2e_record(task, payload))
    return records, resource_outcomes


def parse_problem_selector(value: str) -> tuple[str, int]:
    dataset, separator, index_text = value.partition(":")
    if not separator or not dataset or not index_text:
        raise argparse.ArgumentTypeError(
            "problem selector must use DATASET:INDEX"
        )
    try:
        index = int(index_text)
    except ValueError as error:
        raise argparse.ArgumentTypeError(
            "problem selector index must be an integer"
        ) from error
    if index < 0:
        raise argparse.ArgumentTypeError(
            "problem selector index must be non-negative"
        )
    return dataset, index


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--results-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--bootstrap-samples", type=int, default=10_000)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument(
        "--exclude-problem",
        type=parse_problem_selector,
        action="append",
        default=[],
        metavar="DATASET:INDEX",
        help="exclude an E2E problem (repeatable; applies to all paired modes)",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    manifest = json.loads(args.manifest.read_text())
    verify_manifest(manifest)
    records, resource_outcomes = load_records(
        manifest,
        args.results_dir,
        excluded_problems=args.exclude_problem,
    )
    excluded_problem_set = set(args.exclude_problem)
    excluded_task_count = sum(
        task["config"]["kind"] == "e2e"
        and (
            task["config"]["dataset"], task["config"]["problem_index"]
        ) in excluded_problem_set
        for task in manifest["tasks"]
    )
    records_by_group = {
        group: [record for record in records if group in record["groups"]]
        for group in manifest["groups"]
    }
    system_comparisons = {
        reference: compare_records(
            records_by_group["E1"],
            reference_mode=reference,
            candidate_mode="siftkv",
            bootstrap_samples=args.bootstrap_samples,
            seed=args.seed + index,
        )
        for index, reference in enumerate(
            ("vllm_tts", "baseline", "native_step_ledger", "lmcache")
        )
    }
    generalization_comparisons = {
        group: compare_records(
            records_by_group[group],
            reference_mode="baseline",
            candidate_mode="siftkv",
            bootstrap_samples=args.bootstrap_samples,
            seed=args.seed + 10 + index,
        )
        for index, group in enumerate(("E2", "E3", "E5"))
    }
    ablation_comparisons = {
        ablation: compare_records(
            records_by_group["E6"],
            reference_mode=ablation,
            candidate_mode="siftkv",
            bootstrap_samples=args.bootstrap_samples,
            seed=args.seed + 20 + index,
        )
        for index, ablation in enumerate((
            "no_continuation_ledger",
            "store_all",
            "recompute_winners",
            "no_ancestry_coalescing",
        ))
    }
    comparison_count = sum(map(len, system_comparisons.values()))
    comparison_count += sum(map(len, generalization_comparisons.values()))
    comparison_count += sum(map(len, ablation_comparisons.values()))
    result = {
        "schema_version": 1,
        "manifest_hash": manifest["manifest_hash"],
        "excluded_problems": [
            f"{dataset}:{index}"
            for dataset, index in args.exclude_problem
        ],
        "excluded_task_count": excluded_task_count,
        "record_count": len(records),
        "records": records,
        "resource_outcome_count": len(resource_outcomes),
        "resource_outcomes": resource_outcomes,
        "comparisons": {
            "E1_siftkv_over_baselines": system_comparisons,
            "generalization_siftkv_over_fasttts": generalization_comparisons,
            "E6_full_siftkv_over_ablations": ablation_comparisons,
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({
        "excluded_problems": result["excluded_problems"],
        "excluded_task_count": excluded_task_count,
        "record_count": len(records),
        "resource_outcome_count": len(resource_outcomes),
        "paired_comparison_count": comparison_count,
    }, sort_keys=True))


if __name__ == "__main__":
    main()
