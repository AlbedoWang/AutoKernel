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


def xfer_place(p_seg, c_first, c_last, real, phases):
    """The destination must survive both the communication and its last consumer. In particular a deferred
    gradient's communication can finish long before the optimizer reads the result."""
    from autokernel.mesh.schedule import BLOCKING_KINDS
    if real.kind.startswith("fused_producer:push"):
        return Place(c_first, (p_seg,), tuple(range(p_seg, c_last + 1)))
    if real.kind in BLOCKING_KINDS or real.kind == "ident" or real.kind.startswith("fused"):
        return Place(c_first, (c_first,), tuple(range(c_first, c_last + 1)))
    depth = max(1, real.depth)
    if real.deferred:
        lo, hi = p_seg + 1, p_seg + depth
        issue = tuple(range(lo, min(len(phases) - 1, hi) + 1))
        live = tuple(dict.fromkeys((*issue, *range(lo, c_last + 1))))
    else:
        lo = max(0, c_first - depth, p_seg)
        issue = tuple(range(lo, c_first))
        live = tuple(range(lo, c_last + 1))
    return Place(c_first, issue, live)
