from __future__ import annotations

from dataclasses import dataclass, field
from typing import Mapping, Protocol

from .score_ledger import ScoreLedger


class LayerPayloadStore(Protocol):
    def put(self, handle: str, token_ids: tuple[int, ...], layer_payloads) -> None: ...
    def payload(self, handle: str) -> Mapping[int, object]: ...
    def remove(self, handle: str) -> None: ...
    def close(self) -> None: ...


@dataclass(frozen=True, slots=True)
class VerifierHandle:
    handle_id: int
    tail_node_id: int
    token_count: int
    config_fingerprint: bytes
    ledger: ScoreLedger


@dataclass(slots=True)
class HostSegment:
    node_id: int
    parent_id: int | None
    depth: int
    token_start: int
    token_ids: tuple[int, ...]
    ledger: ScoreLedger
    layer_payloads: Mapping[int, object] = field(default_factory=dict)
    refcount: int = 0
    ready_event: object | None = None
    payload_handle: str | None = None

    @property
    def token_count(self) -> int:
        return len(self.token_ids)


class ContinuationStore:
    """Reference-counted segment tree independent of the tensor allocator."""

    def __init__(self, payload_store: LayerPayloadStore | None = None) -> None:
        self._nodes: dict[int, HostSegment] = {}
        self._handles: dict[int, VerifierHandle] = {}
        self._next_node_id = 0
        self._next_handle_id = 0
        self._payload_store = payload_store

    def create_root(
        self,
        token_ids: tuple[int, ...],
        ledger: ScoreLedger,
        config_fingerprint: bytes,
        *,
        layer_payloads: Mapping[int, object] | None = None,
        ready_event: object | None = None,
    ) -> VerifierHandle:
        if self._nodes:
            raise RuntimeError("a store instance owns exactly one search tree")
        node = self._new_node(
            parent_id=None,
            token_start=0,
            token_ids=token_ids,
            ledger=ledger,
            layer_payloads=layer_payloads or {},
            ready_event=ready_event,
        )
        return self._new_handle(node, config_fingerprint, ledger)

    def commit_child(
        self,
        parent_handle_id: int,
        suffix_ids: tuple[int, ...],
        ledger: ScoreLedger,
        *,
        layer_payloads: Mapping[int, object] | None = None,
        ready_event: object | None = None,
    ) -> VerifierHandle:
        parent_handle = self.get_handle(parent_handle_id)
        parent = self._nodes[parent_handle.tail_node_id]
        if not suffix_ids:
            return self.retain_handle(parent_handle_id, ledger=ledger)
        node = self._new_node(
            parent_id=parent.node_id,
            token_start=parent_handle.token_count,
            token_ids=suffix_ids,
            ledger=ledger,
            layer_payloads=layer_payloads or {},
            ready_event=ready_event,
        )
        parent.refcount += 1
        return self._new_handle(node, parent_handle.config_fingerprint, ledger)

    def retain_handle(
        self, handle_id: int, *, ledger: ScoreLedger | None = None
    ) -> VerifierHandle:
        original = self.get_handle(handle_id)
        node = self._nodes[original.tail_node_id]
        return self._new_handle(
            node, original.config_fingerprint, ledger or original.ledger
        )

    def replace_handle_ledger(
        self, handle_id: int, ledger: ScoreLedger
    ) -> VerifierHandle:
        original = self.get_handle(handle_id)
        updated = VerifierHandle(
            handle_id=original.handle_id,
            tail_node_id=original.tail_node_id,
            token_count=original.token_count,
            config_fingerprint=original.config_fingerprint,
            ledger=ledger,
        )
        self._handles[handle_id] = updated
        return updated

    def release_handle(self, handle_id: int) -> list[HostSegment]:
        handle = self._handles.pop(handle_id)
        node = self._nodes[handle.tail_node_id]
        node.refcount -= 1
        return self._collect_unreferenced(node.node_id)

    def get_handle(self, handle_id: int) -> VerifierHandle:
        try:
            return self._handles[handle_id]
        except KeyError as error:
            raise KeyError(f"unknown verifier handle {handle_id}") from error

    def get_node(self, node_id: int) -> HostSegment:
        return self._nodes[node_id]

    def path(self, handle_id: int) -> tuple[int, ...]:
        node_id: int | None = self.get_handle(handle_id).tail_node_id
        reverse_path: list[int] = []
        while node_id is not None:
            reverse_path.append(node_id)
            node_id = self._nodes[node_id].parent_id
        return tuple(reversed(reverse_path))

    def materialize_tokens(self, handle_id: int) -> tuple[int, ...]:
        tokens: list[int] = []
        for node_id in self.path(handle_id):
            tokens.extend(self._nodes[node_id].token_ids)
        return tuple(tokens)

    def ancestry_union(self, handle_ids: list[int]) -> set[int]:
        union: set[int] = set()
        for handle_id in handle_ids:
            union.update(self.path(handle_id))
        return union

    def clear(self) -> list[HostSegment]:
        released = list(self._nodes.values())
        self._wait_ready(released)
        self._release_payloads(released)
        self._handles.clear()
        self._nodes.clear()
        if self._payload_store is not None:
            self._payload_store.close()
            self._payload_store = None
        return released

    def drop_payloads(self) -> None:
        """Release all KV payloads while preserving token-tree metadata."""
        nodes = list(self._nodes.values())
        self._wait_ready(nodes)
        self._release_payloads(nodes)
        for node in nodes:
            node.layer_payloads = {}
            node.ready_event = None
            node.payload_handle = None

    @property
    def node_count(self) -> int:
        return len(self._nodes)

    @property
    def handle_count(self) -> int:
        return len(self._handles)

    @property
    def root_node_id(self) -> int:
        roots = [node_id for node_id, node in self._nodes.items()
                 if node.parent_id is None]
        if len(roots) != 1:
            raise RuntimeError("continuation store does not have exactly one root")
        return roots[0]

    @property
    def host_payload_bytes(self) -> int:
        return self._payload_bytes(pinned_only=False)

    @property
    def pinned_host_bytes(self) -> int:
        return self._payload_bytes(pinned_only=True)

    def _payload_bytes(self, *, pinned_only: bool) -> int:
        total = 0
        seen: set[int] = set()
        for node in self._nodes.values():
            for payload in node.layer_payloads.values():
                tensors = payload if isinstance(payload, tuple) else (payload,)
                for tensor in tensors:
                    if id(tensor) in seen:
                        continue
                    seen.add(id(tensor))
                    if not hasattr(tensor, "numel") or not hasattr(
                        tensor, "element_size"
                    ):
                        continue
                    if pinned_only:
                        is_pinned = getattr(tensor, "is_pinned", None)
                        if is_pinned is None or not is_pinned():
                            continue
                    total += tensor.numel() * tensor.element_size()
        return total

    def _new_node(
        self,
        *,
        parent_id: int | None,
        token_start: int,
        token_ids: tuple[int, ...],
        ledger: ScoreLedger,
        layer_payloads: Mapping[int, object],
        ready_event: object | None,
    ) -> HostSegment:
        node_id = self._next_node_id
        self._next_node_id += 1
        depth = 0 if parent_id is None else self._nodes[parent_id].depth + 1
        payload_handle = None
        if layer_payloads and self._payload_store is not None:
            payload_handle = f"node-{node_id}"
            self._payload_store.put(payload_handle, token_ids, layer_payloads)
            layer_payloads = self._payload_store.payload(payload_handle)
        node = HostSegment(
            node_id=node_id,
            parent_id=parent_id,
            depth=depth,
            token_start=token_start,
            token_ids=token_ids,
            ledger=ledger,
            layer_payloads=layer_payloads,
            ready_event=ready_event,
            payload_handle=payload_handle,
        )
        self._nodes[node_id] = node
        return node

    def _new_handle(
        self,
        node: HostSegment,
        config_fingerprint: bytes,
        ledger: ScoreLedger,
    ) -> VerifierHandle:
        handle_id = self._next_handle_id
        self._next_handle_id += 1
        handle = VerifierHandle(
            handle_id=handle_id,
            tail_node_id=node.node_id,
            token_count=node.token_start + node.token_count,
            config_fingerprint=config_fingerprint,
            ledger=ledger,
        )
        self._handles[handle_id] = handle
        node.refcount += 1
        return handle

    def _collect_unreferenced(self, node_id: int) -> list[HostSegment]:
        released: list[HostSegment] = []
        current_id: int | None = node_id
        while current_id is not None:
            current = self._nodes[current_id]
            if current.refcount != 0:
                break
            parent_id = current.parent_id
            released.append(self._nodes.pop(current_id))
            if parent_id is not None:
                self._nodes[parent_id].refcount -= 1
            current_id = parent_id
        self._wait_ready(released)
        self._release_payloads(released)
        return released

    def _release_payloads(self, nodes: list[HostSegment]) -> None:
        if self._payload_store is None:
            return
        for node in nodes:
            if node.payload_handle is not None:
                self._payload_store.remove(node.payload_handle)

    @staticmethod
    def _wait_ready(nodes: list[HostSegment]) -> None:
        for node in nodes:
            event = node.ready_event
            if event is not None and not event.query():
                event.synchronize()
