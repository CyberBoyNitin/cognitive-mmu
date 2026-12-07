"""Explicit, validated KV-cache lifecycle state machine with reference counts."""
from __future__ import annotations

from collections import defaultdict
from typing import Any, Callable

from ..core.exceptions import CacheStateError
from .cache_types import CacheState, StorageTier

_ALLOWED: dict[CacheState, set[CacheState]] = {
    CacheState.ALLOCATED: {CacheState.PREFILLING, CacheState.INVALID, CacheState.EVICTED},
    CacheState.PREFILLING: {CacheState.ACTIVE, CacheState.ERROR, CacheState.INVALID},
    CacheState.ACTIVE: {
        CacheState.HOT, CacheState.OFFLOADING, CacheState.EVICTION_PENDING,
        CacheState.INVALID, CacheState.EXPIRED, CacheState.ERROR,
    },
    CacheState.HOT: {
        CacheState.ACTIVE, CacheState.OFFLOADING, CacheState.EVICTION_PENDING,
        CacheState.INVALID, CacheState.EXPIRED,
    },
    CacheState.OFFLOADING: {
        CacheState.OFFLOADED, CacheState.ERROR, CacheState.ACTIVE, CacheState.EVICTED,
    },
    CacheState.OFFLOADED: {
        CacheState.OFFLOADING, CacheState.RESTORING, CacheState.EVICTED,
        CacheState.INVALID, CacheState.EXPIRED,
    },
    CacheState.RESTORING: {CacheState.ACTIVE, CacheState.HOT, CacheState.ERROR, CacheState.OFFLOADED},
    CacheState.EVICTION_PENDING: {CacheState.EVICTED, CacheState.ERROR, CacheState.ACTIVE},
    CacheState.EVICTED: {CacheState.ALLOCATED, CacheState.INVALID},
    CacheState.INVALID: set(),
    CacheState.EXPIRED: set(),
    CacheState.ERROR: {CacheState.INVALID, CacheState.ALLOCATED},
}
_PROTECTED_TARGETS = {CacheState.EVICTED, CacheState.EVICTION_PENDING, CacheState.INVALID}
EventFn = Callable[[str, dict[str, Any]], None]


class CacheLifecycle:
    def __init__(self, event_fn: EventFn | None = None) -> None:
        self.states: dict[str, CacheState] = {}
        self.references: dict[str, int] = defaultdict(int)
        self.pinned: set[str] = set()
        self.event_fn = event_fn

    def _emit(self, event_type: str, payload: dict[str, Any]) -> None:
        if self.event_fn:
            self.event_fn(event_type, payload)

    def initialize(self, address: str, state: CacheState = CacheState.ALLOCATED) -> None:
        self.states[address] = state
        self.references[address] = 0

    def transition_state(self, address: str, target: CacheState, reason: str = "") -> CacheState:
        current = self.states.get(address)
        if current is None:
            raise CacheStateError(f"Unknown cache address: {address}")
        if target in _PROTECTED_TARGETS and (
            address in self.pinned or self.references.get(address, 0) > 0
        ):
            raise CacheStateError(
                f"Cache {address} is pinned or has active references; "
                f"cannot transition to {target.value}"
            )
        if target not in _ALLOWED[current]:
            raise CacheStateError(
                f"Illegal transition {current.value} -> {target.value} for {address}"
            )
        self.states[address] = target
        self._emit(
            "KV_CACHE_STATE_TRANSITION",
            {
                "cache_address": address,
                "from": current.value,
                "to": target.value,
                "reason": reason,
            },
        )
        return target

    def get_state(self, address: str) -> CacheState | None:
        return self.states.get(address)

    def acquire_reference(self, address: str) -> int:
        if address not in self.states:
            raise CacheStateError(f"Unknown cache address: {address}")
        self.references[address] += 1
        return self.references[address]

    def release_reference(self, address: str) -> int:
        if address not in self.states:
            raise CacheStateError(f"Unknown cache address: {address}")
        if self.references[address] <= 0:
            raise CacheStateError(f"No active reference for {address}")
        self.references[address] -= 1
        return self.references[address]

    def pin(self, address: str) -> None:
        if address not in self.states:
            raise CacheStateError(f"Unknown cache address: {address}")
        self.pinned.add(address)

    def unpin(self, address: str) -> None:
        self.pinned.discard(address)

    def is_protected(self, address: str) -> bool:
        return address in self.pinned or self.references.get(address, 0) > 0

    def mark_active(self, address: str) -> None:
        self.transition_state(address, CacheState.ACTIVE, "marked_active")

    def mark_hot(self, address: str) -> None:
        self.transition_state(address, CacheState.HOT, "marked_hot")

    def begin_offload(self, address: str) -> None:
        self.transition_state(address, CacheState.OFFLOADING, "offload_started")

    def complete_offload(self, address: str, tier: StorageTier) -> None:
        target = CacheState.OFFLOADED
        self.transition_state(address, target, f"offloaded_to_{tier.value}")

    def begin_restore(self, address: str) -> None:
        self.transition_state(address, CacheState.RESTORING, "restore_started")

    def complete_restore(self, address: str, tier: StorageTier) -> None:
        target = CacheState.ACTIVE if tier == StorageTier.GPU else CacheState.HOT
        self.transition_state(address, target, f"restored_to_{tier.value}")

    def invalidate_cache(self, address: str, reason: str = "invalidated") -> None:
        self.transition_state(address, CacheState.INVALID, reason)

    def expire_cache(self, address: str) -> None:
        self.transition_state(address, CacheState.EXPIRED, "retention_expired")

    def status(self) -> dict[str, Any]:
        by_state: dict[str, int] = defaultdict(int)
        for state in self.states.values():
            by_state[state.value] += 1
        return {
            "objects": len(self.states),
            "by_state": dict(sorted(by_state.items())),
            "referenced": sum(1 for v in self.references.values() if v > 0),
            "pinned": sorted(self.pinned),
        }
