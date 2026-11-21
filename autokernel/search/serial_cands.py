"""Candidates of serial (ring / streamed) ops for the outer problem.

A serial tiling (x, c, D, dist) becomes one candidate per realization of its step transfers -- the mover fetching the
visiting blocks (copy engine or NCCL), the route (from the block's owner or from the previous holder) and, if it has
rule-3 outputs, the merge site of their partials.  The candidate consumes its inputs in their step-0 layouts (a
visiting input's own shard: usually what its producer emits, so the gather it replaces never appears as a transfer),
produces its outputs in the layout the merge site leaves them (a partial for a later collective, complete at the block
owner, or complete one rank further along the ring), carries its staging buffers as segment memory, and occupies the
link for its step transfers (its segment's comm row).  Kernels are library kernels, one per step (generated kernels
with carried state and in-kernel waits are not built here).
"""
from __future__ import annotations

from autokernel.mesh.ir import Graph, Illegal, alloc_bytes, bytes_local, layout_of
from autokernel.mesh.steps import StepReal, derive_steps, label_of
from autokernel.price.leaf import op_time
from autokernel.price.serial import serial_time
from autokernel.search.real import Real


def serial_candidates(g: Graph, op, tl, seg, m, tab, space, cal=1.0, best_plain=None, absorbed=0.0):
    """[(Cand fields dict)] for one serial tiling; best_plain: the op's cheapest non-serial library price (the prune
    reference, with `absorbed`: the transfers its steps replace)"""
    try:
        sp = derive_steps(g, op, tl)
    except Illegal:
        return [], 0
    if space.prune_serial and best_plain is not None:
        lb = op_time(g, op, tl.base(), m, tab) * cal
        if lb >= best_plain + absorbed:
            return [], 1
    ins = {i: layout_of(g, i, tl, "in") for i in op.inputs}
    has_partial = any(r == "partial" for r in sp.out_rule.values())
    sites = tuple(space.merge_sites) if has_partial else ("collective",)
    if has_partial and any(label_of(g, op, sp, o) == "lse" for o, r in sp.out_rule.items() if r == "partial"):
        # a softmax attention's partial (O, lse) merge is coupled (O rescaled by every part's lse): a transfer folds
        # tensors one by one, so the merge stays inside the serial op (owner_acc / carry); a sigmoid attention's partial
        # is a plain sum (a collective may merge it)
        sites = tuple(x for x in sites if x != "collective") or ("owner_acc",)
    routes = tuple(r for r in space.serial_routes if r == "owner" or (sp.chunks == 1 and sp.arrive)) or ("owner",)
    movers = tuple(space.step_movers) if (sp.arrive or has_partial) else ("ce",)
    out = []
    for site in sites:
        outs = {o: layout_of(g, o, tl, "out", merge_site=site) for o in op.outputs}
        for route in routes:
            for mv in movers:
                real = Real(mv, "step", route, site if has_partial else "")
                B = 3 if route == "neighbor" else 2
                t, link, staging = serial_time(g, op, tl, sp, real, m, tab, B=B)
                out.append(dict(time=t * cal, link=link, ins=dict(ins), outs=dict(outs),
                                out_bytes={o: alloc_bytes(g, lay) for o, lay in outs.items()},
                                steps=sp, step_real=StepReal(route, site), step_mover=mv, mem=staging,
                                prog_key=_key(g, op, tl, sp, real, route, site, B)))
    return out, 0


def _key(g, op, tl, sp, real, route, site, B):
    """the measured-price key of a serial candidate's program (price/serial.serial_key, the movers it runs with)"""
    from autokernel.mesh.steps import derive_program
    from autokernel.price.serial import serial_key
    P = derive_program(g, op, tl, StepReal(route, site), sp)
    cm = "sm_copy" if real.mover == "sm_copy" else "ce"
    return serial_key(g, op, tl, P, "nccl" if (real.mover == "nccl" or route == "neighbor") else cm,
                      "nccl" if (real.mover == "nccl" or site == "carry") else cm, B)
