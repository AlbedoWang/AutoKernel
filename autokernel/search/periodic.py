"""Whole models by layer (PLAN_next M6): the outer problem solved once per (layer type, boundary layouts) and stitched
by a shortest walk over the layer sequence.

Layers interact only through the residual stream between them.  For a layer type and every pair (lambda_in,
lambda_out) of candidate layouts of that stream, the layer's own problem (search/problem.py + MILP: tilings, residency,
transfers, kernels, keep / recompute) is solved with the input fixed to lambda_in and the output required in
lambda_out; a shortest walk over the layers picks the boundary layouts, and the layer plans are renamed into one plan
of the whole model (search/export.py: an ordinary plan JSON, lowered and run as any other).  Identical layers share
their solves (and, through the names-free kernel cache, their kernels).

Candidate boundary layouts (boundary_layouts): the layouts of the stream that the layer's first consumers accept and its
last producer can emit under some tiling, over the mesh -- derived from the ops' tilings, nothing per model."""
from __future__ import annotations

import math

from autokernel.mesh import candidates as C
from autokernel.mesh.ir import Illegal, layout_of


def _key(lay):
    return tuple((u, str(st)) for u, st in lay.per_unit)


def boundary_layouts(g, t_in, t_out, keep=None):
    """[Layout of t_in] a layer can both consume (some tiling of a consumer of t_in requires it) and emit for t_out
    (some tiling of t_out's producer produces it), compared per mesh dim; keep(layout) filters (e.g. no partials)"""
    acc, emit = {}, set()
    for op in g.consumers(t_in):
        for t in C.tilings(g, op):
            try:
                lay = layout_of(g, t_in, t, "in")
            except Illegal:
                continue
            acc.setdefault(_key(lay), lay)
    prod = g.producer(t_out)
    for t in C.tilings(g, prod):
        try:
            emit.add(_key(layout_of(g, t_out, t, "out")))
        except Illegal:
            continue
    out = [lay for k, lay in acc.items() if k in emit and all(st.kind != "P" for _, st in lay.per_unit)]
    if keep is not None:
        out = [lay for lay in out if keep(lay)]
    return out


def shortest_walk(L, cost, first=None, last=None):
    """(total, [lambda_0 .. lambda_L]) minimizing sum_l cost[(lambda_l, lambda_{l+1})] over L layers; first / last: the
    allowed boundary keys at the ends (None: any).  cost: {(a, b): seconds} (missing pairs are infeasible)"""
    keys = sorted({a for a, _ in cost} | {b for _, b in cost})
    dp = {a: (0.0, [a]) for a in keys if first is None or a in first}
    for _ in range(L):
        nxt = {}
        for a, (c0, path) in dp.items():
            for b in keys:
                c = cost.get((a, b))
                if c is None:
                    continue
                if b not in nxt or c0 + c < nxt[b][0]:
                    nxt[b] = (c0 + c, path + [b])
        dp = nxt
    ends = [(c, p) for b, (c, p) in dp.items() if last is None or b in last]
    if not ends:
        return math.inf, None
    return min(ends, key=lambda x: x[0])


def shortest_walk_types(seq, cost, first=None, last=None, first_cost=None, last_cost=None):
    """shortest_walk over a sequence of layer types: cost[type][(a, b)] (missing pairs infeasible); first_cost[a] /
    last_cost[b]: the model's head ending in boundary a / tail starting at b (missing: infeasible)"""
    keys = sorted({k for c in cost.values() for ab in c for k in ab})
    dp = {a: ((first_cost or {}).get(a, 0.0), [a]) for a in keys
          if (first is None or a in first) and (first_cost is None or a in first_cost)}
    for ty in seq:
        nxt = {}
        for a, (c0, path) in dp.items():
            for b in keys:
                c = cost[ty].get((a, b))
                if c is None:
                    continue
                if b not in nxt or c0 + c < nxt[b][0]:
                    nxt[b] = (c0 + c, path + [b])
        dp = nxt
    ends = [(c + (last_cost or {}).get(b, 0.0), p) for b, (c, p) in dp.items()
            if (last is None or b in last) and (last_cost is None or b in last_cost)]
    if not ends:
        return math.inf, None
    return min(ends, key=lambda x: x[0])


def layer_rename(L, l, suffix="_0", stream=("X0", "X1")):
    """name map of the one-layer graph's plan into layer l of an L-layer graph: every layer token '_0' (followed by '_'
    or the end: 'ddown_0_Ha_0' -> 'ddown_l_Ha_l') -> '_l'; the stream X0 / X1 -> X{l} / X{l+1}; in a training graph the
    gradient stream too: the one layer's upstream gradient dX1 -> dX{l+1}_acc (the last layer: the model's dX{L}), its
    accumulated input gradient dX0_acc -> dX{l}_acc (and the accumulating op acc_X0 -> acc_X{l})"""
    import re
    tok = re.compile(re.escape(suffix) + r"(?=_|$)")
    xtok = re.compile(r"(?<=_)" + re.escape(stream[0]) + r"(?=_|$)")
    special = {stream[0]: f"X{l}", stream[1]: f"X{l + 1}", "dX1": f"dX{L}" if l == L - 1 else f"dX{l + 1}_acc",
               "dX0_acc": f"dX{l}_acc", "dX0": f"dX{l}", "acc_X0": f"acc_X{l}"}

    def ren(name):
        if not isinstance(name, str):
            return name
        if name.endswith("#rc"):
            return ren(name[:-3]) + "#rc"
        if name in special:
            return special[name]
        # op names that embed the stream tensor (dnorm1_0_X0: the norm's input-gradient op) follow it to X{l}
        return xtok.sub(f"X{l}", tok.sub(f"_{l}", name))
    return ren


def end_rename(L, end):
    """name map of the head's / tail's plan (solved on the 0-layer graph with that end) into the L-layer model: the head
    writes X0 and, in a training step, reads the stream's accumulated gradient dX0 -> dX0_acc; the tail reads X0 ->
    X{L} and writes its gradient dX0 -> dX{L} (op names that embed the stream follow it)"""
    import re
    if end == "head":
        special = {"dX0": "dX0_acc"}
        return lambda n: special.get(n, n) if isinstance(n, str) else n
    xtok = re.compile(r"(?<=_)X0(?=_|$)")
    special = {"X0": f"X{L}", "dX0": f"dX{L}"}

    def ren(n):
        if not isinstance(n, str):
            return n
        if n.endswith("#rc"):
            return ren(n[:-3]) + "#rc"
        return special[n] if n in special else xtok.sub(f"X{L}", n)
    return ren


def _ren_key(k, mp):
    """a transfer key of a plan JSON ('phase|producer|tensor|layout', 'producer|tensor|layout', 'tensor|layout'; a
    producer may be 'param:<w>' / 'phase:<op>') with every name field renamed; layouts and phases are not names"""
    def one(x):
        for pre in ("param:", "fwd:", "bwd:", "opt:", "rfold:"):
            if x.startswith(pre):
                return pre + mp.get(x[len(pre):], x[len(pre):])
        return mp.get(x, x)
    return "|".join(one(x) for x in k.split("|"))


def _part_names(ren, data, names, index):
    names = set(names)
    graph = data.get("graph")
    scoped = {}
    if graph is not None:
        generated = {t["name"] for t in graph["tensors"]} | {op["name"] for op in graph["ops"]}
        suffix = f"_part{index}"
        for name in generated - names:
            scoped[name] = name[:-3] + suffix + "#rc" if name.endswith("#rc") else name + suffix
        names.update(generated)
    names.update(s["op"] for s in data.get("segments", ()))
    names.update(p["tensor"] for f in data.get("frags", ()) for p in (*f["ins"], *f["outs"]))

    def linked(name):
        return scoped[name] if name in scoped else ren(name)

    return linked, data, names


def _stitch_graph(base, parts):
    """Compose the saved part graphs in the model's forward and backward orders."""
    from dataclasses import replace
    from autokernel.mesh.egraph import Extraction
    from autokernel.mesh.ir import Graph
    from autokernel.mesh.serialize import graph_from_json
    from autokernel.search.export import rename_tensors

    g = Graph(base.name, base.mesh)
    g.axes, g.tensors, g.params = dict(base.axes), dict(base.tensors), dict(base.params)
    g.inputs, g.outputs = list(base.inputs), list(base.outputs)
    g.saved, g.definitions = dict(base.saved), dict(base.definitions)
    g.optional = dict(getattr(base, "optional", {}))
    g.recompute_aliases = dict(getattr(base, "recompute_aliases", {}))
    if hasattr(base, "meta"):
        g.meta = base.meta
    rows, extractions = [], []
    for ren, data, names in parts:
        if data.get("graph") is None:
            op_names = {ren(n) for n in names}
            rows.append([op for op in base.ops if op.name in op_names])
            continue
        local = graph_from_json(base, data["graph"])
        mapping = {n: ren(n) for n in names if ren(n) != n}
        for name, axis in local.axes.items():
            if g.axes.setdefault(name, axis) != axis:
                raise Illegal(f"{name}: incompatible axes in stitched graphs")
        for name, tensor in local.tensors.items():
            linked = replace(tensor, name=ren(name))
            previous = g.tensors.setdefault(linked.name, linked)
            if (previous.axes, previous.dtype) != (linked.axes, linked.dtype):
                raise Illegal(f"{ren(name)}: incompatible tensor storage at a model boundary")
        g.params.update(rename_tensors(local.params, mapping))
        g.saved.update(rename_tensors(local.saved, mapping))
        g.definitions.update(rename_tensors(local.definitions, mapping))
        g.optional.update(rename_tensors(getattr(local, "optional", {}), mapping))
        g.recompute_aliases.update(rename_tensors(getattr(local, "recompute_aliases", {}), mapping))
        rows.append(rename_tensors(local.ops, mapping))
        if local.extraction is not None:
            extractions.append(rename_tensors(local.extraction, mapping))

    g.ops = [op for phase in ("fwd", "bwd", "opt") for row in (reversed(rows) if phase == "bwd" else rows)
             for op in row if op.phase == phase]
    g._prod = {t: op for op in g.ops for t in op.outputs}
    if len(g._prod) != sum(len(op.outputs) for op in g.ops) or len({op.name for op in g.ops}) != len(g.ops):
        raise Illegal("stitched graphs contain duplicate operations or producers")
    if extractions:
        g.extraction = Extraction(outputs={n: v for ex in extractions for n, v in ex.outputs.items()},
                                  inputs={n: v for ex in extractions for n, v in ex.inputs.items()},
                                  sources={n: v for ex in extractions for n, v in ex.sources.items()},
                                  residents={n: t for ex in extractions for n, t in ex.residents.items()},
                                  leaves=frozenset(c for ex in extractions for c in ex.leaves),
                                  required=frozenset(c for ex in extractions for c in ex.required),
                                  declared=frozenset(n for ex in extractions for n in ex.declared))
    return g


def stitch(layer_plans, L, names, head=None, tail=None, g=None):
    """one plan JSON of the L-layer graph from per-layer plan JSONs (layer_plans[l] solved on its type's one-layer
    graph); names: every op / tensor / param name of the one-layer graph, or one such set per layer (layer types);
    head / tail: (plan JSON, names) of the model's ends (workloads/head_tail.py), solved on the 0-layer graph.
    g is the whole graph: required when the parts carry constructed fragments, to bind their segment names."""
    from autokernel.search.export import rename_tensors
    from autokernel.mesh.schedule import order
    out = dict(tilings={}, resident={}, input_layouts={}, real={}, keep=[], recompute=[], output_layouts={}, folded=[],
               step_real={}, kernels=[], programs=[])
    parts = [(layer_rename(L, l), d, names[l] if isinstance(names, (list, tuple)) else names) for l, d in enumerate(layer_plans)]
    if head is not None:
        parts.insert(0, (end_rename(L, "head"), head[0], head[1]))
    if tail is not None:
        parts.append((end_rename(L, "tail"), tail[0], tail[1]))
    parts = [_part_names(ren, d, nl, i) for i, (ren, d, nl) in enumerate(parts)]
    optional = {ren(s["op"])[:-3] for ren, d, _ in parts if d.get("graph") is None
                for s in d.get("segments", ()) if s["op"].endswith("#rc")}
    if optional and g is not None:
        from autokernel.mesh.recompute import expand
        g = expand(g, optional)
    if any(d.get("frags") for _, d, _ in parts) and g is None:
        raise Illegal("stitch requires the whole graph to bind constructed fragments")
    if any(d.get("graph") is not None for _, d, _ in parts):
        if g is None:
            raise Illegal("stitch requires the whole workload to compose saved graphs")
        from autokernel.mesh.serialize import graph_to_json
        g = _stitch_graph(g, parts)
        out["graph"] = graph_to_json(g)
    pos = {n: i for i, n in enumerate(order(g))} if g is not None else {}
    for ren, d, nl in parts:
        mp = {n: ren(n) for n in nl if ren(n) != n}
        d = dict(d)
        d.pop("frags", None)                # link typed fragments below; renaming JSON would invalidate their digest
        d.pop("segments", None)
        d.pop("graph", None)
        # keys that embed a tensor name: transfer realizations "<tensor>|<phase>|<layout>", kept transfers "<tensor>|<layout>"
        d["real"] = {_ren_key(k, mp): v for k, v in d.get("real", {}).items()}
        d["keep"] = [_ren_key(k, mp) for k in d.get("keep", [])]
        d = rename_tensors(d, mp)
        for k in ("tilings", "resident", "real", "step_real"):
            out[k].update(d.get(k, {}))
        if d.get("modes") is not None:
            out.setdefault("modes", {}).update(d["modes"])
        for k in ("keep", "recompute", "folded"):
            out[k] += list(d.get(k, []))
        for k in d.get("kernels", []):
            if pos:
                k["seg"] = pos[k["anchor"]]
            out["kernels"].append(k)
        out["programs"] += list(d.get("programs", []))
        out["output_layouts"].update(d.get("output_layouts", {}))

    # the stream between the parts is interior: produced and consumed inside the model.  The model's own boundary:
    # without a head, its input X0 (and in a training step its output dX0_acc); without a tail, its output X{L} (and
    # its input dX{L})
    def interior(n):
        if n.startswith("X") and n[1:].isdigit():
            k = int(n[1:])
            return (0 < k < L) or (k == 0 and head is not None) or (k == L and tail is not None)
        if n.startswith("dX") and n.endswith("_acc") and n[2:-4].isdigit():
            return int(n[2:-4]) > 0 or head is not None
        if n.startswith("dX") and n[2:].isdigit():
            return int(n[2:]) != L or tail is not None
        return False
    out["output_layouts"] = {t: v for t, v in out["output_layouts"].items() if not interior(t)}
    # graph inputs: every part's own (the token ids, a layer's routing idx_l / wts_l, the loss gradient ...), not the
    # interior stream or interior gradients
    keep_in = {}
    for ren, d, nl in parts:
        for t, v in d.get("input_layouts", {}).items():
            n = ren(t) if t in nl else t
            if not interior(n):
                keep_in[n] = v
    out["input_layouts"] = keep_in
    if g is not None:
        out["segments"] = [dict(idx=i, op=n, phase=g.op_by_name(n).phase) for n, i in pos.items()]
        # An input of a part becomes an ordinary produced tensor at the model boundary.
        def producer_key(key):
            k = key.split("|", 4)
            j = 1 if len(k) >= 4 else 0
            if k[j] == "input" and g.producer(k[j + 1]) is not None:
                k[j] = g.producer(k[j + 1]).name
            return "|".join(k)
        out["real"] = {producer_key(k): v for k, v in out["real"].items()}
        out["keep"] = [producer_key(k) for k in out["keep"]]
        if any(d.get("frags") for _, d, _ in parts):
            out["frags"] = _link_frags(g, parts, out, interior)
    return out


def _link_frags(g, parts, plan, interior):
    """Bind existing block moves across parts; only names, interface lifetimes and placement change."""
    from dataclasses import replace
    from autokernel.mesh.frag import frag_from_json, frag_to_json
    from autokernel.mesh.placement import xfer_place
    from autokernel.mesh.schedule import Realization
    from autokernel.search.export import layout_from_json, rename_tensors
    seq = plan["segments"]
    pos = {s["op"]: s["idx"] for s in seq}
    phases = [s["phase"] for s in seq]
    at = dict(pos)
    for k in plan["kernels"]:
        at.update({op: k["seg"] for op in k["ops"]})
    linked, ops, retained = {}, [], {}
    transfer_parts = []

    def native_identity(f):
        tr = dict(f.body.args)["transfer"]
        return tr.pattern == "identity" and tr.src == tr.dst

    def bind_source(producer, segment, segments):
        return segments[segment] if segment >= 0 else (at[producer.name] if producer else -1)

    def place(f, producer, first, last):
        real = Realization(*f.key[4])
        placement = xfer_place(producer, first, last, real, phases)
        if f.body.impl == "routed":
            index_seg = dict(f.body.args)["index_seg"]
            if index_seg > first:
                raise Illegal(f"{f.key[0]}: routing index is produced at {index_seg}, after landing at {first}")
            if index_seg > placement._first_issue:
                placement = replace(placement, issue=tuple(s for s in placement.issue if s >= index_seg),
                                    live=tuple(s for s in placement.live if s >= index_seg))
        end = retained.get((f.key[0], f.key[1], f.outs[0].layout, f.outs[0].mode))
        if end is not None:
            placement = replace(placement, live=tuple(dict.fromkeys((*placement.live, *range(first, end + 1)))))
        occupied = (*placement.issue, placement.seg)
        lifetime = ("seg", min(occupied), max(occupied))

        def bind(work):
            # A terminal LSE companion is scheduled with the value transfer.
            body = work.body
            args = dict(body.args)
            if "members" in args:
                args["members"] = tuple(bind(member) for member in args["members"])
                body = replace(body, args=tuple(args.items()))
            buffers = tuple(replace(b, live=lifetime) if b.live[0] == "seg" else b for b in work.buffers)
            return replace(work, key=(*work.key[:5], producer, first, last), place=placement, body=body, buffers=buffers)

        return bind(f)

    for ren, data, names in parts:
        if not data.get("frags"):
            continue
        local = data.get("segments")
        if not local or any(s["idx"] != i for i, s in enumerate(local)):
            raise Illegal("fragment plan has no canonical segment map; re-export it before stitching")
        segments = tuple(pos[ren(s["op"])] for s in local)
        mp = {n: ren(n) for n in names if ren(n) != n}

        def bind_op(f):
            seg = segments[f.place.seg]
            args = dict(f.body.args)
            steps = f.steps
            members = args.get("members")
            if members:
                args["members"] = tuple(bind_op(m) for m in members)
                if steps is not None:
                    digests = {a.digest: b.digest for a, b in zip(members, args["members"])}
                    steps = replace(steps, steps={r: tuple(replace(st, work=replace(st.work, frag=digests[st.work.frag]))
                                                         if st.work is not None else st for st in row)
                                                  for r, row in steps.steps.items()})
            return replace(f, place=replace(f.place, seg=seg, issue=(seg,), live=(seg,)), steps=steps,
                           body=replace(f.body, args=tuple(args.items())),
                           buffers=tuple(replace(b, live=("seg", seg, seg)) if b.live[0] == "seg" else b for b in f.buffers))

        edges = []
        for payload in data["frags"]:
            old = frag_from_json(payload)
            f = rename_tensors(old, mp)
            if f.kind == "op":
                bound = bind_op(f)
                ops.append(bound)
                at.update((name, bound.place.seg) for name in bound.key)
            else:
                edges.append((old, f))
        transfer_parts.append((data, local, segments, mp, edges))

    # Backward parts are composed in reverse layer order, so bind every producer before linking its edges.
    for data, local, segments, mp, edges in transfer_parts:
        for old, f in edges:
            if f.body.impl == "routed":
                call = dict(f.body.args)
                index = f.ins[-1]
                call["index_seg"] = bind_source(g.producer(index.tensor), call["index_seg"], segments)
                index_work = dict(old.body.args).get("index_work")
                if index_work is not None:
                    sub = rename_tensors(frag_from_json(index_work), mp)
                    call["index_work"] = frag_to_json(place(sub, call["index_seg"], segments[sub.key[-2]], segments[sub.key[-1]]))
                f = replace(f, body=replace(f.body, args=tuple(call.items())))
            t, ph = f.key[:2]
            kept = any(k.split("|")[-2:] == [old.outs[0].tensor, str(old.outs[0].layout)] for k in data.get("keep", ()))
            if kept or max(old.place.live) > old.key[-1]:
                key = (t, ph, f.outs[0].layout, f.outs[0].mode)
                retained[key] = max(retained.get(key, -1), *(segments[i] for i in old.place.live))
            prod = g.producer(f.ins[0].tensor)
            producer = bind_source(prod, old.key[-3], segments)
            first, last = segments[old.key[-2]], segments[old.key[-1]]
            # A part's artificial output check is an interface use. Interior streams leave the part at the
            # end of their own phase, rather than waiting for that part's trailing optimizer segments.
            exit_layout = data.get("output_layouts", {}).get(old.outs[0].tensor)
            is_exit = (prod is None or ph == prod.phase) and exit_layout is not None \
                and layout_from_json(old.outs[0].tensor, exit_layout) == old.outs[0].layout
            if is_exit and interior(t):
                end = max(seg for seg, s in zip(segments, local) if s["phase"] == ph)
                first, last = min(first, end), last if kept else min(last, end)
            elif is_exit:
                last = len(seq) - 1
            f = place(f, producer, first, last)
            key = (t, ph, f.outs[0].layout, f.outs[0].mode)
            if key in linked:
                other = linked[key]
                if other.body != f.body:
                    # An interface's identity input names the materialization supplied by its producer part.
                    if native_identity(f):
                        f, other = other, f
                    elif not native_identity(other):
                        raise Illegal(f"conflicting constructed transfers at interface {t}@{f.outs[0].layout}")
                f = place(f, f.key[-3], min(f.place.seg, other.place.seg), max(f.key[-1], other.key[-1]))
            linked[key] = f

    # A consumer part can start from its predecessor's materialized boundary layout. That buffer remains live
    # through the consumer transfer, and an async prefetch cannot precede its supplier's landing.
    deliveries = {f.outs[0].tensor: key for key, f in linked.items() if f.key[4][0].startswith("fused_producer:push")}
    produced = {}                      # an op's own output layouts: such a source is not another part's boundary
    for f in ops:
        for port in f.outs:
            produced[(port.tensor, port.layout)] = min(produced.get((port.tensor, port.layout), f.place.seg), f.place.seg)
    for key in list(linked):
        f = linked[key]
        tr = dict(f.body.args)["transfer"]
        source = (tr.src.tensor, f.key[1], tr.src, "mat")
        supplier = linked.get(source)
        delivery = deliveries.get(tr.tensor)
        if delivery is not None and linked[delivery].outs[0].layout == tr.src:
            source, supplier = delivery, linked[delivery]
        elif produced.get((tr.src.tensor, tr.src), len(seq)) <= f.place.seg:
            continue                   # (a later part's transfer to that layout is not this one's supplier)
        if source == key or supplier is None or native_identity(supplier):
            continue
        if supplier.place.seg > f.place.seg:
            raise Illegal(f"interface {tr.tensor}@{tr.src} lands after its consumer transfer")
        f = place(f, max(f.key[-3], supplier.place.seg), f.place.seg, f.key[-1])
        args = dict(f.body.args)
        args["via_need"] = True
        f = replace(f, body=replace(f.body, args=tuple(args.items())))
        linked[key] = f
        read_until = f.key[-1] if tr.identity and not any(b.name == "dst" for b in f.buffers) else f.place._copy_read_end
        retained[source] = max(retained.get(source, -1), read_until)
        last = supplier.key[-1]
        if dict(supplier.body.args)["transfer"].identity and not any(b.name == "dst" for b in supplier.buffers):
            last = max(last, read_until)
        linked[source] = place(supplier, supplier.key[-3], supplier.place.seg, last)
    return [frag_to_json(f) for f in (*linked.values(), *ops)]
