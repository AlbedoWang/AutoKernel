"""Candidates of serial (ring / streamed) ops for the outer problem.

A serial tiling (x, c, D, dist) becomes one candidate per realization of its step transfers -- the mover fetching the
visiting blocks (copy engine or NCCL), the route (from the block's owner or from the previous holder) and, if it has
rule-3 outputs, the merge site of their partials.  The candidate consumes its inputs in their step-0 layouts (a
visiting input's own shard: usually what its producer emits, so the gather it replaces never appears as a transfer),
produces its outputs in the layout the merge site leaves them (a partial for a later collective, complete at the block
owner, or complete one rank further along the ring), declares shared persistent scratch, and occupies the
link for its step transfers (its segment's comm row).  Kernels are library kernels, one per step (generated kernels
with carried state and in-kernel waits are not built here).
"""
from __future__ import annotations

from autokernel.mesh.ir import Graph, Illegal, alloc_bytes
from autokernel.mesh.steps import StepReal, derive_steps
from autokernel.mesh.frag import serial_frag
from autokernel.mesh.ledger import serial_scratch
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
    has_partial = any(r == "partial" for r in sp.out_rule.values())
    sites = tuple(space.merge_sites) if has_partial else ("collective",)
    routes = tuple(space.serial_routes)
    movers = tuple(space.step_movers) if (sp.arrive or has_partial) else ("ce",)
    out = []
    for site in sites:
        for route in routes:
            for mv in movers:
                real = Real(mv, "step", route, site if has_partial else "")
                try:
                    frag = serial_frag(g, op, tl, StepReal(route, site), mv)
                    B = dict(frag.body.args)["B"]
                    t, link, _ = serial_time(g, op, tl, frag.steps.plan, real, m, tab, B=B, program=frag.steps)
                except Illegal:
                    continue
                ins, outs = ({p.tensor: p.layout for p in ports} for ports in (frag.ins, frag.outs))
                out.append(dict(time=t * cal, link=link, ins=ins, outs=outs, frag=frag,
                                out_bytes={o: alloc_bytes(g, lay) for o, lay in outs.items()},
                                steps=frag.steps.plan, step_real=StepReal(route, site), step_mover=mv,
                                mem=sum(serial_scratch(frag).values()),
                                prog_key=_key(g, op, tl, frag.steps, real, route, site, B)))
    return out, 0


def _key(g, op, tl, P, real, route, site, B):
    """the measured-price key of a serial candidate's program (price/serial.serial_key, the movers it runs with)"""
    from autokernel.price.serial import serial_key
    cm = "sm_copy" if real.mover == "sm_copy" else "ce"
    return serial_key(g, op, tl, P, "nccl" if (real.mover == "nccl" or route == "neighbor") else cm,
                      "nccl" if (real.mover == "nccl" or site == "carry") else cm, B)
