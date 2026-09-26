from __future__ import annotations

from array import array
from hashlib import sha256
import threading
from time import perf_counter
from typing import Mapping

import torch


class _SegmentedMixedMemoryAllocator:
    """LMCache-compatible allocator backed by bounded host-memory slabs."""

    # CUDA host allocations above 256 MiB are rejected on some otherwise
    # healthy hosts, depending on the driver's current pinned-memory state.
    _MAX_SEGMENT_BYTES = 256 * 2**20
    # The driver can also impose a process-wide registered-memory limit.  Keep
    # a useful pinned hot tier and back the remainder with pageable CPU memory.
    _MAX_PINNED_BYTES = 1 * 2**30

    def __init__(self, capacity_bytes: int) -> None:
        from lmcache.v1.memory_management import TensorMemoryAllocator

        self._lock = threading.Lock()
        self._segments = []
        self._owners: dict[int, tuple[int, object]] = {}
        self._next_segment = 0
        remaining = capacity_bytes
        pinned_remaining = min(capacity_bytes, self._MAX_PINNED_BYTES)
        while remaining:
            pin_memory = pinned_remaining > 0
            segment_bytes = min(
                remaining,
                self._MAX_SEGMENT_BYTES,
                pinned_remaining if pin_memory else remaining,
            )
            try:
                buffer = torch.empty(
                    segment_bytes, dtype=torch.uint8, pin_memory=pin_memory
                )
            except RuntimeError:
                if not pin_memory:
                    raise
                # Pinned registration can fail after sustained layerwise
                # traffic even when ordinary host memory remains available.
                buffer = torch.empty(
                    segment_bytes, dtype=torch.uint8, pin_memory=False
                )
                pin_memory = False
                pinned_remaining = 0
            self._segments.append(TensorMemoryAllocator(buffer))
            remaining -= segment_bytes
            if pin_memory:
                pinned_remaining -= segment_bytes

    def allocate(self, shape, dtype, fmt):
        with self._lock:
            segment_count = len(self._segments)
            for offset in range(segment_count):
                index = (self._next_segment + offset) % segment_count
                segment = self._segments[index]
                memory_obj = segment.allocate(
                    shape, dtype, fmt, parent_allocator=self
                )
                if memory_obj is not None:
                    self._owners[id(memory_obj)] = (index, segment)
                    # Keep filling the current slab so the bounded pinned tier
                    # is exhausted before spilling into pageable slabs.
                    self._next_segment = index
                    return memory_obj
        return None

    def batched_allocate(self, shape, dtype, batch_size, fmt):
        allocated = []
        for _ in range(batch_size):
            memory_obj = self.allocate(shape, dtype, fmt)
            if memory_obj is None:
                self.batched_free(allocated)
                return None
            allocated.append(memory_obj)
        return allocated

    def free(self, memory_obj) -> None:
        with self._lock:
            owner = self._owners.pop(id(memory_obj), None)
            if owner is not None:
                index, segment = owner
                segment.free(memory_obj)
                self._next_segment = index

    def batched_free(self, memory_objs, update_stats: bool = True) -> None:
        del update_stats
        for memory_obj in memory_objs:
            self.free(memory_obj)

    def memcheck(self) -> bool:
        return all(segment.memcheck() for segment in self._segments)


class LMCacheLayerwiseStore:
    """Reference-stable layerwise storage backed by LMCache local CPU."""

    def __init__(
        self, model_name: str, capacity_bytes: int, *, telemetry=None
    ) -> None:
        if capacity_bytes <= 0:
            raise ValueError("LMCache capacity must be positive")
        from lmcache.utils import LayerCacheEngineKey
        from lmcache.v1.config import LMCacheEngineConfig
        from lmcache.v1.storage_backend.local_cpu_backend import LocalCPUBackend

        config = LMCacheEngineConfig.from_defaults(
            local_cpu=True,
            max_local_cpu_size=capacity_bytes / 2**30,
            local_disk=None,
            max_local_disk_size=0,
            remote_url=None,
            remote_serde=None,
            use_layerwise=True,
        )
        self.model_name = model_name
        self.key_type = LayerCacheEngineKey
        self.allocator = _SegmentedMixedMemoryAllocator(capacity_bytes)
        self.backend = LocalCPUBackend(config, self.allocator)
        self._keys: dict[str, tuple[object, ...]] = {}
        self.telemetry = telemetry

    def _add(self, name: str, value: int) -> None:
        if self.telemetry is not None:
            self.telemetry.add(name, value)

    def _add_duration(self, name: str, started: float) -> None:
        if self.telemetry is not None:
            self.telemetry.add_duration(name, perf_counter() - started)

    def _observe_usage(self) -> None:
        if self.telemetry is not None:
            self.telemetry.observe_peak("lmcache_live_bytes", self.live_bytes)

    def put(
        self,
        handle: str,
        token_ids: tuple[int, ...],
        layer_payloads: Mapping[int, tuple[torch.Tensor, torch.Tensor]],
    ) -> None:
        from lmcache.v1.memory_management import MemoryFormat

        if handle in self._keys:
            raise ValueError(f"LMCache handle already exists: {handle}")
        digest_builder = sha256(handle.encode("ascii"))
        digest_builder.update(array("I", token_ids).tobytes())
        digest = digest_builder.hexdigest()
        keys = []
        memory_objs = []
        submitted = False
        transferred = 0
        any_cuda = False
        started = perf_counter()
        try:
            for layer_id, (key, value) in sorted(layer_payloads.items()):
                key_nhd = key[0].transpose(0, 1)
                value_nhd = value[0].transpose(0, 1)
                shape = torch.Size((key_nhd.shape[0], 2, *key_nhd.shape[1:]))
                memory_obj = self.backend.allocate(
                    shape,
                    key_nhd.dtype,
                    fmt=MemoryFormat.KV_T2D,
                    eviction=False,
                )
                if memory_obj is None or memory_obj.tensor is None:
                    raise MemoryError("LMCache local CPU allocator is full")
                packed = memory_obj.tensor
                non_blocking = key_nhd.is_cuda or value_nhd.is_cuda
                packed[:, 0].copy_(key_nhd, non_blocking=non_blocking)
                packed[:, 1].copy_(value_nhd, non_blocking=non_blocking)
                any_cuda = any_cuda or non_blocking
                transferred += memory_obj.get_size()
                cache_key = self.key_type(
                    "vllm",
                    self.model_name,
                    1,
                    0,
                    digest,
                    layer_id,
                )
                keys.append(cache_key)
                memory_objs.append(memory_obj)

            if any_cuda:
                torch.cuda.current_stream().synchronize()
            self.backend.batched_submit_put_task(keys, memory_objs)
            submitted = True
            for memory_obj in memory_objs:
                memory_obj.ref_count_down()
            for cache_key in keys:
                if not self.backend.pin(cache_key):
                    raise RuntimeError("LMCache failed to pin a live payload")
        except Exception:
            if submitted:
                for cache_key in reversed(keys):
                    self.backend.unpin(cache_key)
                    self.backend.remove(cache_key)
            else:
                for memory_obj in reversed(memory_objs):
                    memory_obj.ref_count_down()
            raise
        self._keys[handle] = tuple(keys)
        self._add("lmcache_put_handles", 1)
        self._add("lmcache_put_layers", len(keys))
        self._add("lmcache_put_bytes", transferred)
        self._add_duration("lmcache_put", started)
        self._observe_usage()

    def payload(
        self, handle: str
    ) -> dict[int, tuple[torch.Tensor, torch.Tensor]]:
        started = perf_counter()
        keys = self._keys[handle]
        memory_objs = self.backend.batched_get_blocking(list(keys))
        result = {}
        for cache_key, memory_obj in zip(keys, memory_objs, strict=True):
            if memory_obj is None or memory_obj.tensor is None:
                raise KeyError(f"LMCache miss for {cache_key}")
            packed = memory_obj.tensor
            result[cache_key.layer_id] = (
                packed[:, 0].transpose(0, 1).unsqueeze(0),
                packed[:, 1].transpose(0, 1).unsqueeze(0),
            )
            memory_obj.ref_count_down()
        self._add("lmcache_get_handles", 1)
        self._add("lmcache_get_layers", len(keys))
        self._add_duration("lmcache_get", started)
        return result

    def remove(self, handle: str) -> None:
        started = perf_counter()
        keys = self._keys.pop(handle)
        for cache_key in keys:
            if not self.backend.unpin(cache_key):
                raise RuntimeError("LMCache lost a live payload before release")
            if not self.backend.remove(cache_key):
                raise RuntimeError("LMCache failed to release a payload")
        self._add("lmcache_remove_handles", 1)
        self._add("lmcache_remove_layers", len(keys))
        self._add_duration("lmcache_remove", started)

    @property
    def live_bytes(self) -> int:
        return int(self.backend.usage)

    def close(self) -> None:
        for handle in tuple(self._keys):
            self.remove(handle)
        self.backend.close()
