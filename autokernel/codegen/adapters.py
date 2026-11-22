"""Read and write adapters of the generators (PLAN_next M3 5.3): one table of which boundary mode each generator executes
inside its kernel, through which adapter, and why every other combination is missing.

A window's boundary modes (search/caps.py: the Cap rows a candidate absorbed, recorded as <kind>[:<chunks>] per tensor)
are executed by an adapter at that tensor's read or write point:

  read   staged      a local staging buffer whose row chunks are waited on by flag (streamed all-gather)
         peer        each row loaded from the pointer of its owning rank (gather in the consumer)
         peer_sum    every rank's partial read directly and summed (all-reduce read in the consumer)
         lamport     one-shot exchange with sentinel values (small all-gather / all-reduce)
         mc_reduce   NVLink multicast reduce-load (multimem.ld_reduce): the switch sums the ranks' copies
         peer_axis   every rank's copy as one more axis of the kernel graph (the contract fold: rfold)
  write  progress    per-block progress flags; the copy engine moves finished blocks to their owner (push)
         mc_store    NVLink multicast store (multimem.st) of the own row block into every rank's copy

The adapters' code lives in each generator (the CUDA headers of the GEMM skeletons, the emitted source of the
elementwise generator and of the general engine); this table is the one place that says which generator has which, and
search/providers.py decides executability from it.  A combination not in a row is not executable; the row's `missing`
names what is not implemented."""
from __future__ import annotations

from dataclasses import dataclass, field

READ, WRITE = "read", "write"


@dataclass(frozen=True)
class GenAdapters:
    adapters: dict = field(default_factory=dict)   # boundary mode kind -> (read | write, adapter)
    max_hooked: int | None = None                   # hooked boundaries one kernel takes (None: any number)
    operand: str = ""                               # the spec operand every read adapter must sit on ("A": the first GEMM operand)
    missing: str = ""                               # what is not implemented (the reason the other combinations fail)


GENERATORS = {
    "gemm": GenAdapters(
        {"stream": (READ, "staged")}, 1, "A",
        "TMA GEMM skeleton (codegen/skel/ak_gemm_sm90.cuh): the staged wait on its first operand's row chunks only, "
        "with BM 128 and no split-K; the pushed reduce-scatter runs in the Triton template (Cap push, impl tmpl)"),
    "dual": GenAdapters(
        {"stream": (READ, "staged")}, 1, "A",
        "dual-B GEMM skeleton: the staged wait on the shared first operand only"),
    "ew": GenAdapters(
        {"rread": (READ, "peer_sum"), "lamport": (READ, "lamport"), "mc": (READ, "mc_reduce"),
         "mcrs": (READ, "mc_reduce"), "mcst": (WRITE, "mc_store")}, None, "",
        "elementwise / row generator (codegen/skeletons/ew.py): no staged waits (its inputs are row-local) and no "
        "push (it has no reduction output to scatter)"),
    "attn": GenAdapters(
        {}, 0, "",
        "CUTLASS FMHA prefill skeleton: no adapters; a sequence-split step runs through the general engine "
        "(staged K/V, peer_axis fold) or the host executor (runtime/serial_exec.py)"),
    "decode": GenAdapters(
        {}, 0, "",
        "split-KV decode skeleton: no adapters; the cross-device split-KV merge is the consumer's peer_axis fold "
        "(rfold, general engine) or a library merge"),
    "skinny": GenAdapters(
        {}, 0, "", "skinny-contraction skeleton: no adapters"),
    "grouped": GenAdapters(
        {}, 0, "", "grouped (MoE expert) skeleton: no adapters; dispatch / combine are library all-to-alls"),
    "general": GenAdapters(
        {"stream": (READ, "staged"), "peer": (READ, "peer"), "rread": (READ, "peer_sum"), "lamport": (READ, "lamport"),
         "rfold": (READ, "peer_axis"), "push": (WRITE, "progress"), "mc": (READ, "mc_reduce"),
         "mcrs": (READ, "mc_reduce"), "mcst": (WRITE, "mc_store")}, None, "",
        "general engine (codegen/general.py): multicast uses aligned BF16 vectors"),
}


def kind(mode: str) -> str:
    """the boundary mode's kind: 'stream:4' -> 'stream', 'rfold:L_0' -> 'rfold'"""
    return mode.split(":")[0]


def hooked(modes) -> dict:
    """the boundary modes that need an adapter ({tensor: mode}; local / materialized boundaries dropped)"""
    return {t: v for t, v in (modes or {}).items() if v and v not in ("mat", "local")}


def why_not(gen: str, modes, operands=None) -> str:
    """'' when generator `gen` executes every hooked boundary of `modes` ({tensor: mode}) inside its kernel, else the
    reason.  operands: the generator spec's operand names ({"A": tensor, ...}), for rows bound to one operand."""
    row = GENERATORS[gen]
    hk = hooked(modes)
    if not hk:
        return ""
    if row.max_hooked is not None and len(hk) > row.max_hooked:
        return f"{gen}: {len(hk)} hooked boundaries, the generator takes {row.max_hooked} ({row.missing})"
    for t, v in hk.items():
        a = row.adapters.get(kind(v))
        if a is None:
            return f"{gen}: no adapter for boundary mode {kind(v)!r} ({row.missing})"
        if row.operand and a[0] == READ and (operands is None or operands.get(row.operand) != t):
            return f"{gen}: the {a[1]} adapter sits on operand {row.operand} only ({row.missing})"
    return ""


def adapter_of(gen: str, mode: str):
    """(read | write, adapter name) of the boundary mode in generator `gen`, or None"""
    return GENERATORS[gen].adapters.get(kind(mode))


def in_kernel_waits(gen: str, spec: dict) -> frozenset:
    """The emitted kernel's peer waits. General-engine peer reads use a separate host-issued barrier;
    elementwise peer reads use a co-resident epoch barrier inside the kernel itself.
    """
    if gen == "general":
        return frozenset(n for n, mode in spec.get("src_modes", {}).items() if mode in ("staged", "lamport"))
    if gen == "ew":
        spec = spec.get("esp", spec)
        return frozenset(n for mode in ("rread", "lamport", "mc") for n in spec.get(mode, ()))
    if gen in ("gemm", "dual") and spec.get("hooks", 0) & 1:
        return frozenset((spec["A"],))
    return frozenset()
