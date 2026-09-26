"""Shared metadata and validation for reproducible benchmark artifacts."""

from __future__ import annotations

import os
import ctypes
import random
import statistics
import hashlib
import json
import platform
import threading
import time
from importlib import metadata
from pathlib import Path
from collections.abc import Mapping
from collections.abc import Sequence


PROJECT_ROOT = Path(__file__).resolve().parents[3]


def portable_path(value: str | os.PathLike[str]) -> str:
    """Return a path label that cannot disclose a local account or mount."""
    path = Path(value).expanduser()
    if not path.is_absolute():
        return path.as_posix()
    resolved = path.resolve(strict=False)
    try:
        return resolved.relative_to(PROJECT_ROOT).as_posix()
    except ValueError:
        return f"external/{resolved.name}" if resolved.name else "external"


def sanitize_metadata(value):
    """Recursively anonymize absolute paths before persisting metadata."""
    if isinstance(value, dict):
        return {key: sanitize_metadata(item) for key, item in value.items()}
    if isinstance(value, list):
        return [sanitize_metadata(item) for item in value]
    if isinstance(value, tuple):
        return [sanitize_metadata(item) for item in value]
    if isinstance(value, str) and Path(value).expanduser().is_absolute():
        return portable_path(value)
    return value


class _NVMLMemory(ctypes.Structure):
    _fields_ = [
        ("total", ctypes.c_ulonglong),
        ("free", ctypes.c_ulonglong),
        ("used", ctypes.c_ulonglong),
    ]


class _NVMLClient:
    """Minimal NVML binding for resource sampling without Python extras."""

    def __init__(self, physical_gpu: int) -> None:
        self.library = ctypes.CDLL("libnvidia-ml.so.1")
        self.library.nvmlInit_v2.restype = ctypes.c_int
        self.library.nvmlDeviceGetHandleByIndex_v2.argtypes = [
            ctypes.c_uint,
            ctypes.POINTER(ctypes.c_void_p),
        ]
        self.library.nvmlDeviceGetHandleByIndex_v2.restype = ctypes.c_int
        self.library.nvmlDeviceGetMemoryInfo.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(_NVMLMemory),
        ]
        self.library.nvmlDeviceGetMemoryInfo.restype = ctypes.c_int
        self.library.nvmlShutdown.restype = ctypes.c_int
        self._check(self.library.nvmlInit_v2(), "nvmlInit_v2")
        self.handle = ctypes.c_void_p()
        try:
            self._check(
                self.library.nvmlDeviceGetHandleByIndex_v2(
                    physical_gpu, ctypes.byref(self.handle)
                ),
                "nvmlDeviceGetHandleByIndex_v2",
            )
        except Exception:
            self.library.nvmlShutdown()
            raise

    @staticmethod
    def _check(result: int, operation: str) -> None:
        if result != 0:
            raise RuntimeError(f"{operation} failed with NVML status {result}")

    def used_bytes(self) -> int:
        memory = _NVMLMemory()
        self._check(
            self.library.nvmlDeviceGetMemoryInfo(
                self.handle, ctypes.byref(memory)
            ),
            "nvmlDeviceGetMemoryInfo",
        )
        return int(memory.used)

    def close(self) -> None:
        self._check(self.library.nvmlShutdown(), "nvmlShutdown")


def stable_config_hash(config: Mapping, *, prefix: str = "sha256") -> str:
    """Return a deterministic hash for a JSON-compatible experiment config."""
    rendered = json.dumps(
        config,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
    ).encode("utf-8")
    return f"{prefix}:{hashlib.sha256(rendered).hexdigest()}"


def software_versions() -> dict[str, str | None]:
    """Capture versions that can affect benchmark execution semantics."""
    versions: dict[str, str | None] = {"python": platform.python_version()}
    for distribution in ("torch", "vllm", "flashinfer-python", "lmcache"):
        try:
            versions[distribution] = metadata.version(distribution)
        except metadata.PackageNotFoundError:
            versions[distribution] = None
    return versions


def model_revision(model: str) -> dict[str, str | None]:
    """Identify a local model without hashing multi-gigabyte weight files."""
    path = Path(model)
    config_path = path / "config.json"
    config_digest = None
    declared_revision = None
    if config_path.is_file():
        raw_config = config_path.read_bytes()
        config_digest = hashlib.sha256(raw_config).hexdigest()
        try:
            declared_revision = json.loads(raw_config).get("_commit_hash")
        except (json.JSONDecodeError, AttributeError):
            declared_revision = None
    return {
        "path": portable_path(model),
        "declared_revision": declared_revision,
        "config_sha256": config_digest,
    }


class PeakResourceSampler:
    """Poll process-tree RSS and physical-GPU HBM during a measured region."""

    def __init__(self, physical_gpu: int, interval_s: float = 0.05) -> None:
        if interval_s <= 0:
            raise ValueError("resource sampling interval must be positive")
        self.physical_gpu = physical_gpu
        self.interval_s = interval_s
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._samples = 0
        self._peak_rss = 0
        self._peak_gpu = 0
        self._errors: list[str] = []

    @staticmethod
    def _process_tree_rss() -> int:
        import psutil

        process = psutil.Process()
        processes = [process, *process.children(recursive=True)]
        total = 0
        for item in processes:
            try:
                total += item.memory_info().rss
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                continue
        return total

    def _sample(self) -> None:
        nvml = None
        try:
            nvml = _NVMLClient(self.physical_gpu)
            while not self._stop.is_set():
                self._peak_rss = max(self._peak_rss, self._process_tree_rss())
                self._peak_gpu = max(self._peak_gpu, nvml.used_bytes())
                self._samples += 1
                self._stop.wait(self.interval_s)
            self._peak_rss = max(self._peak_rss, self._process_tree_rss())
            self._peak_gpu = max(self._peak_gpu, nvml.used_bytes())
            self._samples += 1
        except Exception as error:
            self._errors.append(f"{type(error).__name__}: {error}")
        finally:
            if nvml is not None:
                try:
                    nvml.close()
                except Exception as error:
                    self._errors.append(f"{type(error).__name__}: {error}")

    def __enter__(self) -> "PeakResourceSampler":
        self._thread = threading.Thread(target=self._sample, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=max(1.0, 4 * self.interval_s))
            if self._thread.is_alive():
                self._errors.append("resource sampler thread did not stop")

    def snapshot(self) -> dict[str, int | list[str]]:
        return {
            "sample_count": self._samples,
            "peak_process_tree_rss_bytes": self._peak_rss,
            "peak_gpu_memory_used_bytes": self._peak_gpu,
            "sampling_errors": list(self._errors),
        }


def validate_physical_gpu(
    env: Mapping[str, str] | None = None,
    *,
    allowed: Sequence[int] | None = None,
) -> int:
    environment = os.environ if env is None else env
    value = environment.get("CUDA_VISIBLE_DEVICES")
    allowed_override = environment.get("SIFTKV_ALLOWED_PHYSICAL_GPUS")
    try:
        if allowed_override:
            allowed_set = {
                int(index.strip()) for index in allowed_override.split(",")
            }
        elif allowed is not None:
            allowed_set = {int(index) for index in allowed}
        elif value is not None:
            allowed_set = {int(value)}
        else:
            allowed_set = set()
    except ValueError as error:
        raise RuntimeError(
            "SIFTKV_ALLOWED_PHYSICAL_GPUS must be a comma-separated list of GPU indices"
        ) from error
    if not allowed_set:
        raise RuntimeError("SIFTKV_ALLOWED_PHYSICAL_GPUS must not be empty")
    try:
        physical_gpu = int(value) if value is not None else None
    except ValueError as error:
        raise RuntimeError(
            "CUDA_VISIBLE_DEVICES must name one physical GPU"
        ) from error
    if physical_gpu not in allowed_set:
        rendered = ", ".join(str(index) for index in sorted(allowed_set))
        raise RuntimeError(
            f"set CUDA_VISIBLE_DEVICES to one of the allowed physical GPUs: {rendered}"
        )
    return physical_gpu


def vllm_attention_backend(env: Mapping[str, str] | None = None) -> str | None:
    environment = os.environ if env is None else env
    value = environment.get("VLLM_ATTENTION_BACKEND")
    return value.upper() if value else None


def validate_formal_e2e_run(
    *,
    formal_run: bool,
    full_fasttts: bool,
    benchmark_mode: str = "fasttts",
    env: Mapping[str, str] | None = None,
) -> str | None:
    backend = vllm_attention_backend(env)
    if not formal_run:
        return backend
    if benchmark_mode not in {"fasttts", "vllm_tts"}:
        raise ValueError(f"unknown formal benchmark mode: {benchmark_mode}")
    if benchmark_mode == "fasttts" and not full_fasttts:
        raise ValueError("formal E2E runs require --full-fasttts")
    if benchmark_mode == "vllm_tts" and full_fasttts:
        raise ValueError("formal vLLM-TTS runs must not use --full-fasttts")
    if backend != "FLASHINFER":
        raise RuntimeError(
            "formal E2E runs require VLLM_ATTENTION_BACKEND=FLASHINFER"
        )
    return backend


def percentile(values: Sequence[float], quantile: float) -> float:
    if not values:
        raise ValueError("percentile requires at least one value")
    if not 0.0 <= quantile <= 1.0:
        raise ValueError("quantile must be in [0, 1]")
    ordered = sorted(float(value) for value in values)
    position = (len(ordered) - 1) * quantile
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    fraction = position - lower
    return ordered[lower] + fraction * (ordered[upper] - ordered[lower])


def summarize_timing_samples(
    values: Sequence[float],
    *,
    bootstrap_samples: int,
    seed: int,
) -> dict[str, float | int]:
    if not values:
        raise ValueError("timing summary requires at least one value")
    if bootstrap_samples <= 0:
        raise ValueError("bootstrap_samples must be positive")
    samples = [float(value) for value in values]
    generator = random.Random(seed)
    bootstrap_medians = [
        statistics.median(generator.choices(samples, k=len(samples)))
        for _ in range(bootstrap_samples)
    ]
    return {
        "sample_count": len(samples),
        "median": statistics.median(samples),
        "p95": percentile(samples, 0.95),
        "median_ci95_low": percentile(bootstrap_medians, 0.025),
        "median_ci95_high": percentile(bootstrap_medians, 0.975),
    }
