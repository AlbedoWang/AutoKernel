"""How one derived transfer is executed: a single decision per edge.

  mover       nccl | ce | sm_copy | push | pull | mc | l2  who moves the bytes (library collective, copy engine, SM copy
                                                      kernel, the producing kernel writing out, the consuming kernel
                                                      reading in, NVLink multicast: the consumer's reduce-load of every
                                                      rank's copy / the producer's store into every rank's copy, local L2 prefetch)
  gran        tensor | step | tile                   synchronization granularity (whole tensor; per chunk / ring step;
                                                      per tile inside a kernel)
  route       owner | neighbor                       a ring block fetched from its owner or from the previous holder
  merge_site  collective | owner_acc | carry | consumer
                                                      where a partial source is merged
  depth       async issue distance in segments (prefetch / deferral)
  chunks      chunk count of a step-granular gather / push of a non-serial consumer

Every named realization kind is a point of this product (REALIZATION_KINDS); its legality is derived from what the
producer and consumer kernels are (library or generated) and whether the edge belongs to a serial op's steps.
"""
from __future__ import annotations

from dataclasses import dataclass
from itertools import product

MOVERS = ("nccl", "ce", "sm_copy", "push", "pull", "mc")
GRANS = ("tensor", "step", "tile")


@dataclass(frozen=True)
class Real:
    mover: str = "nccl"
    gran: str = "tensor"
    route: str = "owner"
    merge_site: str = ""
    depth: int = 0
    chunks: int = 1
    deferred: bool = False
    handshake: str = ""               # push mover: "" (flag per block) | "lamport" (sentinel values, no flags)

    @property
    def fused(self):
        """bound to a kernel candidate: the kernel moves the bytes, or waits on them inside"""
        return self.mover in ("push", "pull") or self.gran != "tensor"

    def tag(self):
        s = f"{self.mover}/{self.gran}"
        if self.route != "owner":
            s += f"/{self.route}"
        if self.merge_site:
            s += f"/{self.merge_site}"
        if self.chunks != 1:
            s += f"/c{self.chunks}"
        if self.depth:
            s += f"/d{self.depth}" + ("def" if self.deferred else "")
        if self.handshake:
            s += f"/{self.handshake}"
        return s


@dataclass(frozen=True)
class Side:
    """what a transfer's producer / consumer is: a library kernel, a generated kernel, whether its loop can be
    chunked (a GEMM over rows)"""
    is_lib: bool = True
    chunkable: bool = False


LIB = Side(True, False)
GEN = Side(False, True)


def legal_reals(pattern: str, merge: str, prod: Side, cons: Side, serial: bool = False, step_partial: bool = False,
                movers=MOVERS, grans=GRANS, d_max=3):
    """every legal Real of a transfer with the given pattern and partial merge"""
    if pattern in ("identity", "slice", "embed"):
        return [Real("nccl", "tensor")]
    out = []
    for mover, gran in product(movers, grans):
        if mover == "nccl" and (gran == "tile" or pattern == "general"):
            continue                                       # library collectives: their own patterns, at most per chunk
        if mover == "pull" and cons.is_lib:
            continue                                       # the consumer kernel reads the peers itself
        if mover == "push" and prod.is_lib and cons.is_lib:
            continue                                       # some generated kernel writes: the producer's epilogue / the consumer (Lamport)
        if gran == "tile" and (prod.is_lib if mover == "push" else cons.is_lib):
            continue                                       # a per-tile wait lives in a generated kernel
        if mover == "mc":
            # NVLink multicast is done by a kernel's own loads / stores, a whole tensor at a time: a reduce-load sums
            # every rank's copy of a plain-sum partial (consumer side), a store writes into every rank's copy (producer)
            if gran != "tensor" or (merge and merge != "sum") or pattern not in ("all_reduce", "reduce_scatter", "all_gather"):
                continue
            if (cons.is_lib if merge else prod.is_lib):
                continue
        if gran == "step" and not (serial or cons.chunkable or prod.chunkable):
            continue
        if gran == "tensor" and serial:
            continue                                       # a serial op's step transfer is at least step-granular
        sites = merge_sites(mover, gran, step_partial) if merge else ("",)
        routes = ("owner", "neighbor") if pattern == "shift" else ("owner",)
        depths = range(0, d_max + 1) if gran == "tensor" and mover in ("nccl", "ce", "sm_copy") else (0,)
        for site, route, d in product(sites, routes, depths):
            out.append(Real(mover, gran, route, site, d))
    return out


def merge_sites(mover, gran, step_partial):
    if mover == "mc":
        return ["consumer"]                                # the switch sums inside the consumer's load
    out = ["collective"]
    if mover == "push" or (mover in ("ce", "sm_copy") and gran != "tensor"):
        out.append("owner_acc")
    if mover in ("push", "pull"):
        out.append("consumer")
    if step_partial:
        out.append("carry")
    return out


# named realization kinds (schedule.Realization.kind, Cand.modes) as points of the product
REALIZATION_KINDS = {
    "lib": Real("nccl", "tensor"),
    "async": Real("nccl", "tensor", depth=1),
    "prefetch": Real("l2", "tensor", depth=1),
    "copy_ce": Real("ce", "tensor"),
    "copy_sm": Real("sm_copy", "tensor"),
    "fused_consumer:stream_lib": Real("ce", "step"),               # chunked library GEMM, rows gathered per chunk
    "fused_consumer:stream": Real("ce", "tile"),                    # generated GEMM waits on per-chunk flags
    "fused_consumer:pull": Real("pull", "tile"),                    # consumer loads each tile from its owner
    "fused_producer:push_lib": Real("ce", "step", merge_site="owner_acc"),
    "fused_producer:push": Real("push", "tile", merge_site="owner_acc"),
    "fused_consumer:remote_read": Real("pull", "tensor", merge_site="consumer"),
    "lamport": Real("push", "tensor", merge_site="consumer", handshake="lamport"),
    "lamport_ag": Real("sm_copy", "tensor", handshake="lamport"),
    "lamport_a2a": Real("sm_copy", "tensor", handshake="lamport"),
    "lamport_merge": Real("sm_copy", "tensor", handshake="lamport"),
    "fused_consumer:mc": Real("mc", "tensor", merge_site="consumer"),
    "fused_producer:mc": Real("mc", "tensor"),
}


def from_realization(kind: str, depth: int = 0, chunks: int = 1, deferred: bool = False, mode: str = "") -> Real:
    """the Real of a named realization (mode: the consumer's boundary mode, e.g. 'lamport' for a remote_read)"""
    if kind == "fused_consumer:remote_read" and mode == "lamport":
        kind = "lamport"
    r = REALIZATION_KINDS[kind] if kind != "ident" else Real("nccl", "tensor")
    return Real(r.mover, r.gran, r.route, r.merge_site, depth if kind in ("async", "prefetch") else 0,
                chunks, deferred, r.handshake)
