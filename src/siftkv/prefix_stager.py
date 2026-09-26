from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Sequence

from .continuation_store import ContinuationStore
from .telemetry import RuntimeTelemetry


PrefixKey = tuple[int, int, int | None]


@dataclass(slots=True)
class StagedPrefixLayer:
    prefixes: Mapping[PrefixKey, tuple[object, object]]
    started_event: object
    ready_event: object
    tensors: tuple[object, ...]

    def record_stream(self, stream) -> None:
        for tensor in self.tensors:
            tensor.record_stream(stream)


class AncestryUnionPrefixStager:
    """Restore each host ancestry segment once per layer and wave."""

    def __init__(
        self,
        torch_module,
        device,
        telemetry: RuntimeTelemetry | None,
        *,
        coalesce: bool = True,
    ):
        self.torch = torch_module
        self.device = device
        self.telemetry = telemetry
        self.coalesce = coalesce
        self.h2d_stream = torch_module.cuda.Stream(device=device)

    def stage_layer_async(
        self,
        store: ContinuationStore,
        layer_id: int,
        prefix_keys: Sequence[PrefixKey],
        *,
        after_event=None,
    ) -> StagedPrefixLayer:
        torch = self.torch
        paths = {
            key: self._truncated_path(store, key[0], key[1])
            for key in prefix_keys
        }
        max_take_by_node: dict[int, int] = {}
        for path in paths.values():
            for node_id, take in path:
                max_take_by_node[node_id] = max(
                    max_take_by_node.get(node_id, 0), take
                )

        node_tensors: dict[int, tuple[object, object]] = {}
        all_tensors: list[object] = []
        h2d_bytes = 0
        d2d_bytes = 0
        with torch.cuda.stream(self.h2d_stream):
            if after_event is not None:
                self.h2d_stream.wait_event(after_event)
            started_event = torch.cuda.Event(enable_timing=True)
            started_event.record(self.h2d_stream)
            transfer_items = (
                [(node_id, take, None) for node_id, take in max_take_by_node.items()]
                if self.coalesce
                else [
                    (node_id, take, prefix_key)
                    for prefix_key, path in paths.items()
                    for node_id, take in path
                ]
            )
            keyed_tensors: dict[
                tuple[int, PrefixKey | None], tuple[object, object]
            ] = {}
            for node_id, take, owner_key in transfer_items:
                node = store.get_node(node_id)
                if node.ready_event is not None:
                    self.h2d_stream.wait_event(node.ready_event)
                key_host, value_host = node.layer_payloads[layer_id]
                key_view = key_host[0, :, :take, :].transpose(0, 1)
                value_view = value_host[0, :, :take, :].transpose(0, 1)
                key_gpu = torch.empty(
                    key_view.shape,
                    dtype=key_view.dtype,
                    device=self.device,
                )
                value_gpu = torch.empty_like(key_gpu)
                key_gpu.copy_(key_view, non_blocking=True)
                value_gpu.copy_(value_view, non_blocking=True)
                keyed_tensors[(node_id, owner_key)] = (key_gpu, value_gpu)
                if owner_key is None:
                    node_tensors[node_id] = (key_gpu, value_gpu)
                all_tensors.extend((key_gpu, value_gpu))
                h2d_bytes += (key_gpu.numel() + value_gpu.numel()) * key_gpu.element_size()

            prefixes: dict[PrefixKey, tuple[object, object]] = {}
            for prefix_key, path in paths.items():
                if not path:
                    prefixes[prefix_key] = self._empty_prefix(store, layer_id)
                    continue
                parts = [
                    (
                        keyed_tensors[
                            (node_id, None if self.coalesce else prefix_key)
                        ][0][:take],
                        keyed_tensors[
                            (node_id, None if self.coalesce else prefix_key)
                        ][1][:take],
                    )
                    for node_id, take in path
                ]
                if len(parts) == 1:
                    prefixes[prefix_key] = parts[0]
                    continue
                token_count = sum(part[0].shape[0] for part in parts)
                template = parts[0][0]
                key_prefix = torch.empty(
                    (token_count, *template.shape[1:]),
                    dtype=template.dtype,
                    device=self.device,
                )
                value_prefix = torch.empty_like(key_prefix)
                offset = 0
                for key_part, value_part in parts:
                    length = key_part.shape[0]
                    key_prefix[offset:offset + length].copy_(key_part)
                    value_prefix[offset:offset + length].copy_(value_part)
                    offset += length
                prefixes[prefix_key] = (key_prefix, value_prefix)
                all_tensors.extend((key_prefix, value_prefix))
                d2d_bytes += (
                    key_prefix.numel() + value_prefix.numel()
                ) * key_prefix.element_size()

            ready_event = torch.cuda.Event(enable_timing=True)
            ready_event.record(self.h2d_stream)

        if self.telemetry is not None:
            self.telemetry.add("h2d_bytes", h2d_bytes)
            self.telemetry.add("staging_d2d_bytes", d2d_bytes)
            self.telemetry.add(
                "unique_ancestry_layer_segments",
                len(node_tensors) if self.coalesce else len(transfer_items),
            )
        return StagedPrefixLayer(
            prefixes=prefixes,
            started_event=started_event,
            ready_event=ready_event,
            tensors=tuple(all_tensors),
        )

    def _empty_prefix(self, store: ContinuationStore, layer_id: int):
        key, value = store.get_node(store.root_node_id).layer_payloads[layer_id]
        shape = (0, key.shape[1], key.shape[3])
        return (
            self.torch.empty(shape, dtype=key.dtype, device=self.device),
            self.torch.empty(shape, dtype=value.dtype, device=self.device),
        )

    @staticmethod
    def _truncated_path(
        store: ContinuationStore, handle_id: int, token_count: int
    ) -> tuple[tuple[int, int], ...]:
        remaining = token_count
        result: list[tuple[int, int]] = []
        for node_id in store.path(handle_id):
            if remaining <= 0:
                break
            node = store.get_node(node_id)
            take = min(node.token_count, remaining)
            if take:
                result.append((node_id, take))
            remaining -= take
        if remaining:
            raise RuntimeError("continuation tree is shorter than requested prefix")
        return tuple(result)
