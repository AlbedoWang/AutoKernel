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


def peer_outputs(frag):
    """The outputs a fragment declares in a peer-accessed space (a multicast store's destination, mesh/frag.py): the
    runtime allocates them for the whole step (live_segments above, runtime/alloc PEER_SPACES), not from the producing
    segment to the last reader as an ordinary produced tensor"""
    if frag is None:
        return frozenset()
    outs = {p.tensor for p in frag.outs}
    return frozenset(b.name for b in frag.buffers if b.name in outs and b.space in ("symm", "mc", "flags"))


def workspace_key(frag, name):
    """The saved runtime cache owner, or None for a per-task allocation. Names distinguish an owner's buffers."""
    owner = dict(dict(frag.body.args).get("shared", ())).get(name)
    return (name, owner) if owner is not None else None


def workspace_groups(frags):
    """Persistent non-serial allocations and the candidate indices that require each one."""
    groups = {}
    for i, f in enumerate(frags):
        if f is None:
            continue
        allocations = {a[0] for a in dict(f.body.args).get("allocations", ())}
        for b in f.buffers:
            if b.live != ("run",):
                continue
            if not b.name.startswith("context:") and (f.kind != "op" or (f.steps is not None and b.name not in allocations)):
                continue
            shared = workspace_key(f, b.name)
            key = ("shared", shared) if shared is not None else (i, b.name)
            previous, users = groups.setdefault(key, (b, []))
            if previous != b:
                raise Illegal(f"{b.name}: shared workspace declarations disagree")
            users.append(i)
    return tuple(groups.values())


def optimizer_reserve(frag, mem_model):
    """The legacy resident-state estimate replaced by this optimizer fragment's concrete declarations."""
    if frag is None or not any(b.name == "state:master" for b in frag.buffers):
        return 0
    import math
    allocations = dict((name, shape) for name, shape, _, _ in dict(frag.body.args)["allocations"])
    return math.prod(allocations["state:master"]) * (mem_model["master"] + mem_model["opt"])


def resident_allocation_bytes(g, layout, mem_model):
    """The arena charge for a resident tile plus any modeled state allowance."""
    from autokernel.mesh.ir import alloc_bytes
    from autokernel.mesh.schedule import resident_bytes_per_elt
    from autokernel.runtime.alloc import _ceil

    tensor = g.tensors[layout.tensor]
    size = alloc_bytes(g, layout)
    allowance = resident_bytes_per_elt(g, layout.tensor, mem_model) - tensor.esize
    return _ceil(size) + (size // tensor.esize) * allowance


def serial_scratch(frag):
    """Per-space sizes of SerialExec's shared workspace. Each local view is aligned as Scratch.empty does.

    Serial ops fence reuse of this workspace across ranks; a model shares the largest requirement per space,
    held for the whole run. This is distinct from ordinary peer buffers, which the arena never reuses.
    """
    sizes = dict(local=0, symm=0, flags=0)
    if frag is not None and frag.steps is not None and frag.steps.source == "serial":
        from autokernel.runtime.alloc import _ceil
        bound = {a[0] for a in dict(frag.body.args).get("allocations", ())}
        for b in frag.buffers:
            if b.live == ("run",) and b.name not in bound:
                sizes[b.space] += _ceil(b.bytes) if b.space == "local" else b.bytes
        for space in ("symm", "flags"):
            sizes[space] = _ceil(sizes[space])
    return sizes


def op_scratch(frag, nseg):
    """Segment-local scratch an op fragment declares (a library leaf's fp32 work and merge buffers), by segment.

    Not its outputs (the produced-tensor rows hold those until their last reader), not run-long workspace
    (workspace_groups) and not a serial program's shared scratch (serial_scratch)."""
    if frag is None or frag.kind != "op" or frag.steps is not None:
        return {}
    outputs = {p.tensor for p in frag.outs}
    per = {}
    for b in frag.buffers:
        if b.name in outputs or b.live in (("run",), ("xfer",)) or b.space != "local" or b.name.startswith("context:"):
            continue
        for s in live_segments(b, frag.place, nseg):
            per[s] = per.get(s, 0) + b.bytes
    return per
