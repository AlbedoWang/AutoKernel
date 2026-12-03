"""Candidates of serial (ring / streamed) ops for the outer problem.

A serial tiling (x, c, D, dist) becomes one candidate per realization of its step transfers -- the mover fetching the
visiting blocks (copy engine or NCCL), the route (from the block's owner or from the previous holder) and, if it has
rule-3 outputs, the merge site of their partials.  The candidate consumes its inputs in their step-0 layouts (a
visiting input's own shard: usually what its producer emits, so the gather it replaces never appears as a transfer),
produces its outputs in the layout the merge site leaves them (a partial for a later collective, complete at the block
owner, or complete one rank further along the ring), declares shared persistent scratch, and occupies the
link for its step transfers (its segment's comm row). Each step executes its selected library or carried kernel.
"""
from __future__ import annotations

from autokernel.mesh.ir import Graph, Illegal, Unsupported, alloc_bytes
from autokernel.mesh.steps import StepReal, _check_library_folds, derive_steps
from autokernel.mesh.frag import _serial_base, _serial_library, carry_frag
from autokernel.mesh.ledger import serial_scratch
from autokernel.mesh.serial import carried_spec
from autokernel.price.leaf import op_time
from autokernel.price.serial import _causal_step_uses_shape, serial_time
from autokernel.runtime.dispatch import _cp_flash_fits
from autokernel.search.boundary import _n_dots
from autokernel.search.real import Real
from autokernel.search.space import MERGE_SITES, SERIAL_ROUTES, STEP_MOVERS


def serial_candidates(g: Graph, op, tl, seg, m, tab, best_plain=None, absorbed=0.0):
    """[(Cand fields dict)] for one serial tiling; best_plain: the op's cheapest non-serial library price (the prune
    reference, with `absorbed`: the transfers its steps replace)"""
    try:
        sp = derive_steps(g, op, tl)
    except Illegal:
        return [], 0
    try:
        leaf, impl = _serial_library(g, op)
    except Unsupported:
        leaf, impl = op, None
    prune_lib = False
    # A gathered leaf's estimate is not a lower bound on independently priced causal rectangles.
    regional_causal = impl is not None and _causal_step_uses_shape(g, leaf, sp, impl)
    if impl is not None and best_plain is not None and not regional_causal:
        # sound under the model: the op's base candidate plus the transfers the steps absorb is no dearer
        lb = op_time(g, op, tl.base(), m, tab)
        prune_lib = lb >= best_plain + absorbed
    has_partial = any(r == "partial" for r in sp.out_rule.values())
    sites = MERGE_SITES if has_partial else ("collective",)
    routes = SERIAL_ROUTES
    movers = STEP_MOVERS if (sp.arrive or has_partial) else ("ce",)
    flash = impl == "cudnn" and regional_causal and _cp_flash_fits(g, leaf, tl.base(), m.name)
    out, carried = [], {}
    for site in sites:
        library = impl is not None and not prune_lib
        if library:
            try:
                _check_library_folds(g, leaf, sp, site)
            except Illegal:
                library = False
        for route in routes:
            for mv in movers:
                real = Real(mv, "step", route, site if has_partial else "")
                try:
                    # The generated arm replaces the regional member before it is admitted.
                    frag = _serial_base(g, leaf, tl, StepReal(route, site), mv, impl or "lib")
                except Illegal:
                    continue
                choices = [(frag, None, None, None)] if library else []
                if library and flash:
                    alternate = _serial_base(g, leaf, tl, StepReal(route, site), mv, "flash")
                    choices.append((alternate, None, None, None))
                try:
                    if site not in carried:
                        # a step body with a contraction runs as its library kernel: no carried generated body
                        carried[site] = None if _n_dots(g, op) else carried_spec(g, op, frag, m)
                    variant = carried[site]
                    if variant is not None:
                        gen, compute, finish = carry_frag(g, frag, variant, m)
                        key = variant.spec["fn"] if variant.finalize is None else (variant.spec["fn"], variant.finalize["fn"])
                        choices.append((gen, compute, key, finish))
                except Illegal:
                    pass
                for chosen, compute, body_key, finish in choices:
                    B = dict(chosen.body.args)["B"]
                    try:
                        t, link, _ = serial_time(g, op, tl, chosen.steps.plan, real, m, tab, B=B,
                                                 program=chosen.steps, compute=compute, body_key=body_key, finish=finish,
                                                 ranks=dict(chosen.body.args).get("ranks"), impl=chosen.body.impl)
                    except Illegal:
                        continue
                    ins, outs = ({p.tensor: p.layout for p in ports} for ports in (chosen.ins, chosen.outs))
                    out.append(dict(time=t, link=link, ins=ins, outs=outs, frag=chosen,
                                    out_bytes={o: alloc_bytes(g, lay) for o, lay in outs.items()},
                                    steps=chosen.steps.plan, step_real=StepReal(route, site), step_mover=mv,
                                    mem=sum(serial_scratch(chosen).values()),
                                    prog_key=_key(g, op, tl, chosen.steps, real, route, site, B, body_key, chosen.body.impl)))
    return out, int(prune_lib and not out)


def _key(g, op, tl, P, real, route, site, B, body_key=None, impl=None):
    """the measured-price key of a serial candidate's program (price/serial.serial_key, the movers it runs with)"""
    from autokernel.price.serial import serial_key
    cm = "sm_copy" if real.mover == "sm_copy" else "ce"
    return serial_key(g, op, tl, P, "nccl" if (real.mover == "nccl" or route == "neighbor") else cm,
                      "nccl" if (real.mover == "nccl" or site == "carry") else cm, B, body_key, impl)
