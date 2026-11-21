"""Interpret a fragment's declared buffer lifetime for the solver and arena assembly."""
from autokernel.mesh.ir import Illegal


def live_segments(buffer, place, nseg):
    if buffer.space in ("symm", "mc", "flags") or buffer.live == ("run",):
        return tuple(range(nseg))
    if buffer.live == ("xfer",):
        return place.live
    if len(buffer.live) == 3 and buffer.live[0] == "seg":
        return tuple(range(buffer.live[1], buffer.live[2] + 1))
    raise Illegal(f"{buffer.name}: invalid buffer lifetime {buffer.live}")
