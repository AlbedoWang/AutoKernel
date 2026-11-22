"""Segment placement shared by transfer pricing, memory accounting and execution."""
from dataclasses import dataclass


@dataclass(frozen=True)
class Place:
    seg: int                          # landing / work segment
    issue: tuple                      # segments charged for communication
    live: tuple                       # destination lifetime, including its consumers

    @property
    def _first_issue(self):
        return self.issue[0] if self.issue else self.seg

    @property
    def _copy_read_end(self):
        """Last segment that can still read a materialized copy's source."""
        return max((self.seg, *self.issue))


def xfer_place(p_seg, c_first, c_last, real, phases, periodic=False):
    """A periodic layer wraps communication into its neighbor's corresponding phase.

    The destination must survive both that communication and its last consumer. In particular a deferred
    gradient's communication can finish long before the optimizer reads the result.
    """
    from autokernel.mesh.schedule import BLOCKING_KINDS
    if real.kind.startswith("fused_producer:push"):
        return Place(c_first, (p_seg,), tuple(range(p_seg, c_last + 1)))
    if real.kind in BLOCKING_KINDS or real.kind == "ident" or real.kind.startswith("fused"):
        return Place(c_first, (c_first,), tuple(range(c_first, c_last + 1)))
    depth = max(1, real.depth)
    nfwd = phases.count("fwd")
    if real.deferred:
        lo, hi = p_seg + 1, p_seg + depth
        nb = sum(ph != "opt" for ph in phases)
        if periodic and nfwd <= p_seg < nb and hi >= nb:
            issue = tuple(s if s < nb else nfwd + s - nb for s in range(lo, hi + 1))
        else:
            issue = tuple(range(lo, min(len(phases) - 1, hi) + 1))
        live = tuple(dict.fromkeys((*issue, *range(lo, c_last + 1))))
    else:
        lo = c_first - depth
        if not periodic:
            lo = max(0, lo, p_seg)
        wrap = lambda s: s if s >= 0 else nfwd + s
        issue = tuple(wrap(s) for s in range(lo, c_first))
        live = tuple(wrap(s) for s in range(lo, c_last + 1))
    return Place(c_first, issue, live)
