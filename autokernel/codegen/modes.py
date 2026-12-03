"""The general engine's boundary modes: which adapter executes each boundary mode a window absorbed (search/caps.py: the
Cap rows a candidate took, recorded as <kind>[:<chunks>] per tensor) at that tensor's read or write point.

  read   staged      a local staging buffer whose row chunks are waited on by flag (streamed all-gather)
         peer        each row loaded from the pointer of its owning rank (gather in the consumer)
         peer_sum    every rank's partial read directly and summed (all-reduce read in the consumer)
         lamport     one-shot exchange with sentinel values (small all-gather / all-reduce)
         mc_reduce   NVLink multicast reduce-load (multimem.ld_reduce): the switch sums the ranks' copies
         peer_axis   every rank's copy as one more axis of the kernel graph (the contract fold: rfold)
  write  progress    per-block progress flags; the copy engine moves finished blocks to their owner (push)
         mc_store    NVLink multicast store (multimem.st) of the own row block into every rank's copy

The per-generator table this replaces (codegen/adapters.py) went with the hand-written skeletons (PLAN_redesign 5.2):
the general engine is the only generator; the grouped packed-row launch takes no hooked boundary."""
from __future__ import annotations

READ, WRITE = "read", "write"

ADAPTERS = {"stream": (READ, "staged"), "peer": (READ, "peer"), "rread": (READ, "peer_sum"), "lamport": (READ, "lamport"),
            "rfold": (READ, "peer_axis"), "push": (WRITE, "progress"), "mc": (READ, "mc_reduce"),
            "mcrs": (READ, "mc_reduce"), "mcst": (WRITE, "mc_store")}


def kind(mode: str) -> str:
    """the boundary mode's kind: 'stream:4' -> 'stream', 'rfold:L_0' -> 'rfold'"""
    return mode.split(":")[0]


def hooked(modes) -> dict:
    """the boundary modes that need an adapter ({tensor: mode}; local / materialized boundaries dropped)"""
    return {t: v for t, v in (modes or {}).items() if v and v not in ("mat", "local")}


def adapter_of(mode: str):
    """(read | write, adapter name) of the boundary mode in the general engine, or None"""
    return ADAPTERS.get(kind(mode))


def in_kernel_waits(spec: dict) -> frozenset:
    """the general-engine kernel's peer waits: its staged and Lamport reads (the inputs it spins on in-kernel)"""
    if spec.get("kind", "general") != "general":
        return frozenset()
    return frozenset(n for n, mode in spec.get("src_modes", {}).items() if mode in ("staged", "lamport"))
