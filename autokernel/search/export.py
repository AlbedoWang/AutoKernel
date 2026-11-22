"""Plan JSON: the MILP solution as an executable plan.

An exported plan is the mesh-level `schedule.Assignment` (tilings, parameter residency, input / output layouts, transfer
realizations, keep / recompute, serial step realizations) plus `kernels` -- one record per generated kernel the solver
chose (window ops, anchor, boundary layouts, modes and the code-generation spec of its kernel plan) -- and `programs`.
`frags` preserves selected library/generated bodies and constructed edges: ports, sources, placement and free views."""
from __future__ import annotations

from autokernel.mesh.ir import Dist, Layout, R, State, Tiling
from autokernel.mesh.schedule import Assignment, Realization


def layout_to_json(lay: Layout):
    out = []
    for u, st in lay.per_unit:
        e = [u, st.kind, st.axis, st.dist.kind if st.dist else None, st.dist.arg if st.dist else None, st.merge]
        if (st.dist is not None and st.dist.rot) or st.over is not None:
            e.append(st.dist.rot if st.dist else 0)        # a ring step's rotated shard
        if st.over is not None:
            e.append(st.over)
        out.append(e)
    return out


def layout_from_json(tname, d):
    per = []
    for e in d:
        u, kind, axis, dk, da, merge = e[:6]
        if kind == "R":
            st = R
        elif kind == "S":
            st = State("S", axis, Dist(dk, da or "", e[6] if len(e) > 6 else 0))
        else:
            st = State("P", merge=merge, over=e[7] if len(e) > 7 else None)
        per.append((u, st))
    return Layout(tname, "mesh", tuple(sorted(per)))


def transfer_to_json(tr):
    """A constructed block transfer, including its rank moves; execution does not derive them again."""
    from dataclasses import asdict
    return dict(tensor=tr.tensor, src=layout_to_json(tr.src), dst=layout_to_json(tr.dst), group=list(tr.group),
                **({"src_tensor": tr.src.tensor} if tr.src.tensor != tr.tensor else {}),
                moves=[asdict(m) for m in tr.moves], pattern=tr.pattern, merge_dims=list(tr.merge_dims),
                merge=tr.merge, merge_axis=tr.merge_axis, embed=list(tr.embed))


def transfer_from_json(d):
    from autokernel.mesh.transfer import Move, Transfer
    moves = tuple(Move(m["src"], m["dst"], tuple((ax, tuple(tuple(r) for r in ranges)) for ax, ranges in m["region"]))
                  for m in d["moves"])
    t = d["tensor"]
    return Transfer(t, layout_from_json(d.get("src_tensor", t), d["src"]), layout_from_json(t, d["dst"]), tuple(d["group"]), moves,
                    d["pattern"], tuple(d["merge_dims"]), d["merge"], d["merge_axis"], tuple(d["embed"]))


def tiling_to_json(t: Tiling):
    d = dict(op=t.op, map=[[u, a, d.kind, d.arg] for u, a, d in t.map], accept_partial=[list(x) for x in t.accept_partial])
    if t.mesh_serial:
        x, c, D, dist = t.mesh_serial
        d["serial"] = [x, c, list(D), dist.kind]
    return d


def tiling_from_json(d):
    ser = ()
    if d.get("serial"):
        x, c, D, dk = d["serial"]
        ser = ((x, c, tuple(D), Dist(dk)),)
    return Tiling("mesh", d["op"], tuple((u, a, Dist(k, arg or "")) for u, a, k, arg in d["map"]), ser,
                  accept_partial=tuple(tuple(x) for x in d.get("accept_partial", [])))


def assignment_to_json(asg: Assignment):
    from autokernel.mesh.frag import frag_to_json
    return dict(
        tilings={op: tiling_to_json(t) for op, t in asg.tilings.items()},
        resident={w: layout_to_json(l) for w, l in asg.resident.items()},
        input_layouts={t: layout_to_json(l) for t, l in asg.input_layouts.items()},
        real={"|".join(k): dict(kind=r.kind, depth=r.depth, chunks=r.chunks, deferred=r.deferred,
                              **({"sync": r.sync} if r.sync else {})) for k, r in asg.real.items()},
        keep=["|".join(k) for k in asg.keep],
        recompute=sorted(asg.recompute),
        output_layouts={t: layout_to_json(l) for t, l in getattr(asg, "output_layouts", {}).items()},
        folded=sorted(getattr(asg, "folded", set())),
        **({"modes": asg.modes} if asg.modes is not None else {}),
        **({"frags": [frag_to_json(f) for f in asg.frags]} if asg.frags else {}),
        **({"segments": list(asg.segments)} if asg.segments else {}),
        **({"graph": asg.graph} if asg.graph is not None else {}),
        **({"step_real": {op: dict(route=r.route, merge_site=r.merge_site, mover=getattr(r, "mover", "ce"),
                                   **({"prog_key": r.prog_key, "pred_us": r.pred_us} if getattr(r, "prog_key", "") else {}))
                          for op, r in asg.step_real.items()}} if getattr(asg, "step_real", None) else {}),
    )


def assignment_from_json(d):
    from autokernel.mesh.frag import frag_from_json
    asg = Assignment(
        tilings={op: tiling_from_json(t) for op, t in d["tilings"].items()},
        resident={w: layout_from_json(w, l) for w, l in d["resident"].items()},
        input_layouts={t: layout_from_json(t, l) for t, l in d["input_layouts"].items()},
        real={tuple(k.split("|", 4)): Realization(**r) for k, r in d.get("real", {}).items()},
        keep={tuple(k.split("|")) for k in d.get("keep", [])},
        recompute=set(d.get("recompute", [])),
        modes=d.get("modes"),
        frags=tuple(frag_from_json(f) for f in d.get("frags", ())),
        segments=tuple(d.get("segments", ())),
        graph=d.get("graph"),
    )
    asg.output_layouts = {t: layout_from_json(t, l) for t, l in d.get("output_layouts", {}).items()}
    asg.folded = set(d.get("folded", []))
    from types import SimpleNamespace
    asg.step_real = {op: SimpleNamespace(route=r["route"], merge_site=r["merge_site"], mover=r.get("mover", "ce"),
                                       **{k: r[k] for k in ("prog_key", "pred_us") if k in r})
                     for op, r in d.get("step_real", {}).items()}
    return asg


def assignment_from_solution(p, sol) -> Assignment:
    """The MILP's picks as an Assignment. Realizations retain phase and input mode in Transfer.key;
    materialized and absorbed consumers of the same tensor/layout require separate transfers."""
    g = p.g
    tilings, folded = {}, set(p.by_op) - sol["pick"].keys()
    for op, ci in sol["pick"].items():
        if g.op_by_name(op).phase == "opt":
            continue
        c = p.cands[ci]
        if op != c.op:                                # covered by a cluster candidate
            tilings[op] = c.cover_tilings[op]
            folded.add(op)
        else:
            tilings[op] = c.tiling
    resident = {w: p.resident[w][j] for w, j in sol["res"].items()}
    real, keep = {}, set()
    for (t, ph, dsts), xi in sol["real"].items():
        if xi is None:
            continue
        xf = p.xfers[xi]
        if xf.real.kind == "ident":
            continue
        prod = g.producer(xf.src.tensor)
        pk = prod.name if prod else (f"param:{t}" if t in g.params else "input")
        mode = p.needs[(t, ph, dsts)].get("mode")
        key = (ph, pk, t, str(xf.dst)) + ((mode,) if mode else ())
        real[key] = xf.real
    for op, ci in sol["pick"].items():
        c = p.cands[ci]
        for t, mode in c.modes.items():
            if mode == "push":
                real[(op, t, str(c.outs[t]))] = Realization("fused_producer:push")
            elif mode.startswith("plib"):
                ch = int(mode.split(":")[1]) if ":" in mode else 1
                real[(op, t, str(c.outs[t]))] = Realization("fused_producer:push_lib", chunks=ch)
        # Legacy clusters still describe an edge from the folded producer's logical output.
        if op == c.op and c.frag is None:
            for co in c.cover_tilings:
                cop = g.op_by_name(co)
                for yo in cop.outputs:
                    if yo in g.op_by_name(c.op).inputs:
                        from autokernel.mesh.ir import layout_of
                        lay = layout_of(g, yo, c.tiling, "in")
                        real[(co, yo, str(lay))] = Realization("fused_consumer:remote_read")
    for (t, dsts) in sol.get("keep", ()):
        t = getattr(g, "recompute_aliases", {}).get(t, t)
        xf = p.xfers[sol["real"][(t, "fwd", dsts)]]
        prod = g.producer(xf.src.tensor)
        pk = prod.name if prod else (f"param:{t}" if t in g.params else "input")
        keep.add((pk, t, dsts))
    asg = Assignment(tilings, resident, dict(p.fixed_inputs), real, keep, set(sol.get("recompute", ())))
    if g.extraction is not None:
        from autokernel.mesh.serialize import graph_to_json
        asg.graph = graph_to_json(g)
    asg.modes = {op: dict(p.cands[ci].modes) for op, ci in sol["pick"].items()}
    from dataclasses import replace
    from autokernel.search.mesh_problem import _selected_lifetimes, _stream_copies, _stream_fragment
    ends = _selected_lifetimes(p, sol["real"], sol.get("keep", ()))
    chosen = set(sol["pick"].values())
    stream_copies = _stream_copies(p, chosen, set(sol["real"].values()) - {None})
    frags = []
    for key, xi in sol["real"].items():
        if xi is None or p.xfers[xi].frag is None:
            continue
        frag = _stream_fragment(p, xi, stream_copies)
        last = ends.get(xi, frag.key[-1])
        if last > frag.key[-1]:
            live = tuple(dict.fromkeys((*frag.place.live, *range(frag.place.seg, last + 1))))
            frag = replace(frag, place=replace(frag.place, live=live))
            if p.xfers[xi].real.kind == "ident":
                frag = replace(frag, key=(*frag.key[:-1], last))
        frags.append(frag)
    for t, dst in sol.get("keep", ()):
        source = getattr(g, "recompute_aliases", {}).get(t, t)
        if source == t:
            continue
        from autokernel.mesh.frag import xfer_frag
        xf = p.xfers[sol["real"][(source, "fwd", dst)]]
        frag = xfer_frag(g, t, xf.dst, p.needs[(t, "bwd", dst)]["dst"], Realization("ident"),
                         xf.c_first, p.needs[(t, "bwd", dst)]["segs"], p.phase_of_seg, phase="bwd")
        # This identity reads an existing materialization, not the tensor's producer-layout allocation.
        frags.append(replace(frag, body=replace(frag.body, args=(*frag.body.args, ("via_need", True)))))
    for ci in sorted(chosen):
        c = p.cands[ci]
        for f in c.edges:
            if f.steps.source != "scatter":
                continue
            t = f.outs[0].tensor
            uses = [(p.cands[j].seg, ph) for (name, ph, _), need in p.needs.items() if name == t
                    for j in need["consumers"] if j in chosen]
            uses += [(s, ph) for (name, ph, _), need in p.needs.items() if name == t and need.get("forced")
                     for s in need["segs"]]
            if not uses or (t in g.outputs and t not in getattr(p, "output_layouts", {})):
                uses.append((len(p.seq) - 1 if t in g.outputs else c.seg, g.op_by_name(c.op).phase))
            first, last = min(s for s, _ in uses), max(s for s, _ in uses)
            phases = {ph for _, ph in uses}
            phase = next(iter(phases)) if len(phases) == 1 else "mixed"
            real = Realization(*f.key[4])
            from autokernel.mesh.placement import xfer_place
            frags.append(replace(f, key=(t, phase, *f.key[2:5], c.seg, first, last),
                                 place=xfer_place(c.seg, first, last, real, p.phase_of_seg)))
    asg.frags = tuple(frags) + tuple(p.cands[i].frag for i in sorted(set(sol["pick"].values())) if p.cands[i].frag is not None)
    asg.segments = tuple(dict(idx=i, op=n, phase=p.phase_of_seg[i]) for i, n in enumerate(p.seq))
    asg.output_layouts = dict(getattr(p, "output_layouts", {}))
    asg.folded = folded
    for op, ci in sol["pick"].items():                  # serial ops' step realizations
        c = p.cands[ci]
        if getattr(c, "steps", None) is not None and op == c.op:
            from types import SimpleNamespace
            sr = c.step_real
            asg.step_real[op] = SimpleNamespace(route=sr.route, merge_site=sr.merge_site, mover=c.step_mover,
                                                prog_key=getattr(c, "prog_key", ""), pred_us=c.time * 1e6)
    return asg


# ------------------------------------------------------------------------------------------ generated kernels
def from_solution(p, sol):
    """the MILP's picks as an executable plan: the Assignment plus one record per chosen generated kernel"""
    from autokernel.codegen.skeletons.gemm import spec_from_plan
    from autokernel.search.providers import _plan_storage
    g = p.g
    asg = assignment_from_solution(p, sol)
    kernels = []
    for ci in sorted(set(sol["pick"].values())):
        c = p.cands[ci]
        if getattr(c, "provider", "lib") == "mirage":     # a Mirage µGraph kernel (search/mirage.py): its tuned spec
            e = c.kernel
            kernels.append(dict(ops=list(c.window), anchor=p.seq[c.seg], seg=c.seg, ins={t: layout_to_json(l) for t, l in c.ins.items()},
                                outs={t: layout_to_json(l) for t, l in c.outs.items()}, modes={}, spec=dict(e.codegen[1]),
                                pred_us=c.time * 1e6, analytic_us=c.time * 1e6, analytic_body_us=c.time * 1e6, plan="mirage",
                                variant="mirage", measure_key=e.measure_key, family=list(e.family_key), alts=[], provider="mirage"))
            asg.folded -= set(c.window)
            continue
        if c.frag is not None and c.frag.body.impl == "program":
            asg.folded -= set(c.window)
            continue
        if getattr(c, "provider", "lib") != "gen":
            continue
        if getattr(c, "kernel", None) is None and c.frag is not None and c.frag.body.impl == "gen":
            # a candidate carried by its constructed fragment alone (a saved plan's kernel): the record is the fragment's
            from autokernel.kernel.cost import MODEL_REV
            from autokernel.search.providers import GEN_REV
            spec = dict(c.frag.body.args)["spec"]
            kernels.append(dict(ops=list(c.window), anchor=p.seq[c.seg], seg=c.seg,
                                ins={t: layout_to_json(l) for t, l in c.ins.items()},
                                outs={t: layout_to_json(l) for t, l in c.outs.items()}, modes=dict(c.modes), spec=spec,
                                pred_us=c.time * 1e6, analytic_us=c.time * 1e6, analytic_body_us=c.time * 1e6,
                                plan="", variant="", measure_key="", family="", alts=[],
                                model_rev=MODEL_REV, gen_rev=GEN_REV.get(spec.get("kind", "gemm"), 1)))
            asg.folded -= set(c.window)
            continue
        e = _renamed(c.kernel)
        outs = list(e.plan.kg.outputs) + list(e.plan.kg.stats)
        from autokernel.kernel.kir import _dots
        nd = len(_dots(e.plan.kg, {}))
        cg = getattr(e, "codegen", None)              # the provider's spec: what was priced is what runs
        if c.frag is not None and c.frag.body.impl == "gen":
            spec = dict(c.frag.body.args)["spec"]
        elif cg is not None:
            spec = _codegen_record(e.plan.kg, c.window, *cg)
        elif nd == 2:
            from autokernel.codegen.skeletons.attn import AttnError, attn_spec
            from autokernel.codegen.skeletons.decode import decode_spec
            from autokernel.codegen.skeletons.gemm import dual_spec_from_plan
            storage = _plan_storage(g, e, outs + list(e.plan.kg.inputs))
            try:
                try:
                    spec = decode_spec(e.plan, storage)
                    spec.pop("head_stride", None)
                except AttnError:
                    spec = attn_spec(e.plan, storage)
                    spec["kind"] = "attn"
            except AttnError:
                spec = dual_spec_from_plan(e.plan, _plan_storage(g, e, outs))
                spec["hooks"] = 1 if any(v.startswith("stream:") for v in c.modes.values()) else 0
        elif nd == 1:
            spec = spec_from_plan(e.plan, _plan_storage(g, e, outs)[outs[0]])
            spec["kind"] = "gemm"
            spec["hooks"] = 1 if any(v.startswith("stream:") for v in c.modes.values()) else 0
            spec["fields"] = [list(f) for f in spec["fields"]]
            for k in ("m_axes", "n_axes", "k_axes"):
                spec[k] = list(spec[k])
        else:
            from autokernel.codegen.skeletons.ew import ew_spec
            from autokernel.search.providers import ew_modes
            esp = ew_spec(e.plan.kg, _plan_storage(g, e, outs), world=g.mesh.world, **ew_modes(c.modes))
            if not (esp["mc"] or esp["mcst"]):
                del esp["mc"], esp["mcst"]
            spec = _ew_record(e.plan.kg, esp, c.window)
        from autokernel.kernel.cost import MODEL_REV
        from autokernel.search.providers import GEN_REV
        alts = [dict(spec=_codegen_record(e.plan.kg, c.window, kind, sp_), measure_key=skey, analytic_body_us=an * 1e6, family=fam,
                     model_rev=MODEL_REV, gen_rev=GEN_REV.get(kind, 1))
                for kind, sp_, skey, an, fam in getattr(e, "alts", [])]
        kernels.append(dict(ops=list(c.window), anchor=p.seq[c.seg], seg=c.seg, ins={t: layout_to_json(l) for t, l in c.ins.items()},
                            outs={t: layout_to_json(l) for t, l in c.outs.items()}, modes=dict(c.modes), spec=spec,
                            pred_us=c.time * 1e6, analytic_us=getattr(e, "analytic", e.price) * 1e6,
                            analytic_body_us=getattr(e, "analytic", e.price) * 1e6, plan=e.plan.describe(),
                            variant=e.variant, measure_key=getattr(e, "measure_key", ""), family=e.family_key, alts=alts,
                            model_rev=MODEL_REV, gen_rev=GEN_REV.get(spec.get("kind", "gemm"), 1)))
        asg.folded -= set(c.window)
    asg.kernels = kernels
    asg.programs = [list(p.programs[j].anchors) for j in sol.get("programs", ())]
    return asg


def rename_tensors(obj, ren):
    """deep copy of obj with every tensor name renamed (ren: old -> new): Tensor leaves, dict keys and string values
    equal to a name, including rfold's statistic reference, at any depth (kernel graphs, plans, codegen specs).
    The copy keeps expression ids and sharing."""
    import copy
    import enum
    obj = copy.deepcopy(obj)
    done = {}

    def walk(x):
        if isinstance(x, str):
            if x.startswith("rfold:"):
                return "rfold:" + ren.get(x[6:], x[6:])
            return ren.get(x, x)
        if x is None or isinstance(x, (int, float, bool, bytes)):
            return x
        if id(x) in done:
            return done[id(x)]
        if isinstance(x, dict):
            done[id(x)] = x
            items = list(x.items())
            x.clear()
            for k, v in items:
                x[walk(k)] = walk(v)
            return x
        if isinstance(x, list):
            done[id(x)] = x
            x[:] = [walk(v) for v in x]
            return x
        if isinstance(x, tuple):
            t = tuple(walk(v) for v in x)
            t = type(x)(*t) if hasattr(x, "_fields") else t
            done[id(x)] = t
            return t
        if isinstance(x, (set, frozenset)):
            t = type(x)(walk(v) for v in x)
            done[id(x)] = t
            return t
        if isinstance(x, enum.Enum):
            return x
        if hasattr(x, "__dict__") and not isinstance(x, type) and not callable(x):
            done[id(x)] = x
            for a, v in list(vars(x).items()):          # every string renamed exactly once (maps may chain: a->b, b->c)
                object.__setattr__(x, a, walk(v))
            return x
        return x
    return walk(obj)


def _renamed(e):
    """the provider entry of an isomorphic window reached through the names-free cache, in this window's tensor names"""
    ren = getattr(e, "rename", None)
    if not ren:
        return e
    import copy
    e2 = copy.copy(e)
    e2.plan = rename_tensors(e.plan, ren)
    if getattr(e, "codegen", None) is not None:
        e2.codegen = rename_tensors(e.codegen, ren)
    if getattr(e, "alts", None):
        e2.alts = rename_tensors(e.alts, ren)
    e2.rename = None
    return e2


def plan_to_json(asg):
    d = assignment_to_json(asg)
    d["kernels"] = getattr(asg, "kernels", [])
    if getattr(asg, "programs", None):
        d["programs"] = asg.programs
    return d


def plan_from_json(d):
    asg = assignment_from_json(d)
    asg.kernels = d.get("kernels", [])
    asg.programs = d.get("programs", [])
    return asg


def _codegen_record(kg, window, kind, spec):
    """JSON record of a generator spec (the provider's (kind, spec))"""
    if kind == "ew":
        return _ew_record(spec.get("kg", kg), dict(spec["esp"]), window)
    sp = dict(spec)
    sp["kind"] = kind
    sp.pop("head_stride", None)
    if kind == "gemm":
        sp["fields"] = [list(f) for f in sp["fields"]]
        for k in ("m_axes", "n_axes", "k_axes"):
            sp[k] = list(sp[k])
    return sp


def _ew_record(kg, esp, window):
    """generated elementwise / row / column kernel record; a kernel with remote-read inputs also carries its body
    (the same kernel reading those inputs locally) -- what a measurement times, the hook formula adds the reads"""
    import hashlib

    from autokernel.codegen.skeletons.ew import source
    fn = "ew_" + hashlib.sha1(("+".join(window) + repr(sorted((k, str(v)) for k, v in esp.items()))).encode()).hexdigest()[:10]
    src, names = source(kg, esp, fn)
    # in-kernel waits: one co-resident wave (the launcher clamps)
    remote = bool(esp["rread"] or esp.get("lamport") or esp.get("mc") or esp.get("mcst"))
    spec = dict(kind="ew", fn=fn, src=src, names=list(names), mode=esp["mode"], grid_hint=_ew_grid(esp), col=esp.get("col"),
                rread=list(esp["rread"]), lamport=list(esp.get("lamport") or []), cap=remote)
    if esp.get("mc") or esp.get("mcst"):
        spec["mc"], spec["mcst"] = list(esp.get("mc") or []), list(esp.get("mcst") or [])
    if remote:
        spec["body_fn"] = fn + "_b"
        spec["body_src"], _ = source(kg, dict(esp, rread=[], lamport=[], mc=[], mcst=[], cap=True), spec["body_fn"])
    spec["shapes"] = {n: [esp["sizes"].get(a, kg.axes[a]) for a in t["axes"]] for n, t in esp["tensors"].items()}
    spec["dtypes"] = {n: t["dtype"] for n, t in esp["tensors"].items()}
    spec["io"] = {n: t["io"] for n, t in esp["tensors"].items()}
    return spec


def _ew_grid(esp):
    import math
    from autokernel.codegen.skeletons.ew import THREADS, VEC
    if esp["mode"] in ("ew", "col"):
        n = math.prod(esp["sizes"][a] for a in esp["space"]) // VEC
        return max(1, min(-(-n // THREADS), 132 * 8))
    kept = [a for a in esp["space"] if a != esp["r"]]
    rows = max(1, min(math.prod(esp["sizes"][a] for a in kept) if kept else 1, 132 * 8))
    from autokernel.codegen.skeletons.ew import LAM_SPREAD_GRID, lam_spread
    return max(rows, LAM_SPREAD_GRID) if lam_spread(esp) else rows
