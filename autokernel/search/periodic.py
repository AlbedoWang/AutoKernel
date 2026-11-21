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
        return special[n] if n in special else xtok.sub(f"X{L}", n)
    return ren


def _ren_key(k, mp):
    """a transfer key of a plan JSON ('phase|producer|tensor|layout', 'producer|tensor|layout', 'tensor|layout'; a
    producer may be 'param:<w>' / 'phase:<op>') with every name field renamed; layouts and phases are not names"""
    def one(x):
        for pre in ("param:", "fwd:", "bwd:", "opt:"):
            if x.startswith(pre):
                return pre + mp.get(x[len(pre):], x[len(pre):])
        return mp.get(x, x)
    return "|".join(one(x) for x in k.split("|"))


def stitch(layer_plans, L, names, head=None, tail=None):
    """one plan JSON of the L-layer graph from per-layer plan JSONs (layer_plans[l] solved on its type's one-layer
    graph); names: every op / tensor / param name of the one-layer graph, or one such set per layer (layer types);
    head / tail: (plan JSON, names) of the model's ends (workloads/head_tail.py), solved on the 0-layer graph"""
    from autokernel.search.export import rename_tensors
    out = dict(tilings={}, resident={}, input_layouts={}, real={}, keep=[], recompute=[], output_layouts={}, folded=[],
               step_real={}, kernels=[], programs=[])
    parts = [(layer_rename(L, l), d, names[l] if isinstance(names, (list, tuple)) else names) for l, d in enumerate(layer_plans)]
    if head is not None:
        parts.insert(0, (end_rename(L, "head"), head[0], head[1]))
    if tail is not None:
        parts.append((end_rename(L, "tail"), tail[0], tail[1]))
    for ren, d, nl in parts:
        mp = {n: ren(n) for n in nl if ren(n) != n}
        d = dict(d)
        # keys that embed a tensor name: transfer realizations "<tensor>|<phase>|<layout>", kept transfers "<tensor>|<layout>"
        d["real"] = {_ren_key(k, mp): v for k, v in d.get("real", {}).items()}
        d["keep"] = [_ren_key(k, mp) for k in d.get("keep", [])]
        d = rename_tensors(d, mp)
        for k in ("tilings", "resident", "real", "step_real"):
            out[k].update(d.get(k, {}))
        for k in ("keep", "recompute", "folded"):
            out[k] += list(d.get(k, []))
        out["kernels"] += list(d.get("kernels", []))
        out["programs"] += list(d.get("programs", []))
        for t, v in d.get("output_layouts", {}).items():
            out["output_layouts"][ren(t) if t in nl else t] = v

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
    return out
