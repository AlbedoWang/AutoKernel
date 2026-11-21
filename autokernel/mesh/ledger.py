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


def serial_scratch(frag):
    """Per-space sizes of SerialExec's shared workspace. Each local view is aligned as Scratch.empty does.

    Serial ops fence reuse of this workspace across ranks; a model shares the largest requirement per space,
    held for the whole run. This is distinct from ordinary peer buffers, which the arena never reuses.
    """
    sizes = dict(local=0, symm=0, flags=0)
    if frag is not None and frag.steps is not None:
        from autokernel.runtime.alloc import ALIGN
        for b in frag.buffers:
            if b.live == ("run",):
                sizes[b.space] += ((b.bytes + ALIGN - 1) // ALIGN * ALIGN) if b.space == "local" else b.bytes
    return sizes
