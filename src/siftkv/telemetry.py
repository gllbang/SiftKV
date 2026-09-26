from __future__ import annotations

from collections import defaultdict
from contextlib import contextmanager
from dataclasses import dataclass, field
from time import perf_counter
from typing import Iterator


@dataclass(slots=True)
class RuntimeTelemetry:
    counters: dict[str, int] = field(default_factory=lambda: defaultdict(int))
    durations_s: dict[str, float] = field(
        default_factory=lambda: defaultdict(float)
    )
    peaks: dict[str, int | float] = field(
        default_factory=lambda: defaultdict(int)
    )
    pending_cuda_intervals: list[tuple[str, object, object]] = field(
        default_factory=list
    )

    def add(self, name: str, value: int) -> None:
        self.counters[name] += value

    def observe_peak(self, name: str, value: int | float) -> None:
        self.peaks[name] = max(self.peaks[name], value)

    def add_duration(self, name: str, seconds: float) -> None:
        self.durations_s[name] += seconds

    def add_cuda_interval(self, name: str, started, finished) -> None:
        self.pending_cuda_intervals.append((name, started, finished))

    def collect_cuda_intervals(self, *, synchronize: bool = False) -> None:
        pending = []
        for name, started, finished in self.pending_cuda_intervals:
            if synchronize:
                finished.synchronize()
            if finished.query():
                self.add_duration(name, started.elapsed_time(finished) / 1000.0)
            else:
                pending.append((name, started, finished))
        self.pending_cuda_intervals = pending

    @contextmanager
    def time(self, name: str) -> Iterator[None]:
        start = perf_counter()
        try:
            yield
        finally:
            self.durations_s[name] += perf_counter() - start

    def snapshot(self, *, synchronize_cuda: bool = False) -> dict[str, int | float]:
        self.collect_cuda_intervals(synchronize=synchronize_cuda)
        result: dict[str, int | float] = {}
        result.update(self.counters)
        result.update({f"{key}_s": value for key, value in self.durations_s.items()})
        result.update({f"peak_{key}": value for key, value in self.peaks.items()})
        h2d = self.durations_s.get("h2d_cuda", 0.0)
        if h2d:
            result["h2d_compute_overlap_ratio"] = min(
                1.0, self.durations_s.get("h2d_compute_overlap", 0.0) / h2d
            )
        result["pending_cuda_intervals"] = len(self.pending_cuda_intervals)
        return result
