"""Static arena allocator: first-fit interval placement of buffers by live range.
Returns offsets into one arena per space and the arena sizes; peak = Σ live bytes at the busiest segment
is reported next to the arena size so fragmentation is visible."""
from __future__ import annotations

ALIGN = 256


def _ceil(n):
    return (n + ALIGN - 1) // ALIGN * ALIGN


PEER_SPACES = ("symm", "flags")    # written / read by peers on their own timelines


def allocate(buffers, nseg):
    """buffers: [Buffer]. Returns (offsets: id -> (space, offset), arena_bytes: space -> bytes, peak_live: space -> bytes)
    Peer-accessed spaces are not reused across buffers: a live range is one rank's timeline, but a peer pulls from /
    pushes into / sets flags in this rank's copy on *its* timeline, which may lag or lead by any number of segments
    (only the step-end barrier bounds it) -- a fast rank pushing into a region a slow rank's peers still pull from
    corrupts it.  Reuse there would need a cross-rank barrier per reuse."""
    offsets, arena, peak = {}, {}, {}
    buffers = [b for b in buffers if not b.alias]
    for space in sorted({b.space for b in buffers}):
        bs = [b for b in buffers if b.space == space]
        # longest live first, then largest
        bs.sort(key=lambda b: (-(b.live[1] - b.live[0]), -b.nbytes, b.id))
        placed = []                   # (offset, end, first, last)
        top = 0
        for b in bs:
            n = _ceil(b.nbytes)
            f, l = (0, nseg) if space in PEER_SPACES else b.live
            # candidate gaps: between placed blocks that overlap in time
            busy = sorted((o, e) for o, e, bf, bl in placed if not (bl < f or bf > l))
            off, cur = None, 0
            for o, e in busy:
                if o - cur >= n:
                    off = cur
                    break
                cur = max(cur, e)
            if off is None:
                off = cur
            placed.append((off, off + n, f, l))
            offsets[b.id] = (space, off)
            top = max(top, off + n)
        arena[space] = top
        live = [0] * max(1, nseg)
        for b in bs:
            for s in range(b.live[0], b.live[1] + 1):
                if 0 <= s < len(live):
                    live[s] += _ceil(b.nbytes)
        peak[space] = max(live)
    return offsets, arena, peak
