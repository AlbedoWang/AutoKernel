"""IR-0 space size by local enumeration with the real functions of autokernel (imported, not modified), no pricing.

For the Llama-3-8B prefill layer traced alone (workloads/llama_torch.build_layer, batch 1, S tokens) on one study mesh,
after the e-graph extraction search/problem.structure applies (mesh/extract.expand), the space search/problem.build
would build, counted before any price:
  per op    mesh tilings (mesh/candidates.tilings, serial loops included) and the candidates made of them:
            library leaves (search/mesh_problem._library_candidates: one per legal op_frag x capable implementation,
            + the causal flash variant), library edge rows (_add_edge_cands: chunked gather / push), serial
            realizations (search/serial_cands.serial_candidates: merge site x route x mover x {library, flash,
            carried}), generated windows (search/problem.build: joint_tilings x boundary_specs = kappas)
  per need  (tensor, consumer layout): its source layouts and the realizations of every legal derived transfer
            (search/mesh_problem._refresh_transfers: _plain_xfers lib / async depths / Lamport, _view_xfers, fused
            modes), one per landing segment
Price-based steps are NOT applied (so the counts bound the built ones from above): the generated kappas the
generator cannot plan (no-plan), the serial prune against the base tiling (prune_lib), the serial Pareto set, the
carried generated step body (counted where serial.carried_spec's structural conditions hold), transfer constructions
that fail (xfer_frag / transfer_time raising Illegal; only the Lamport kinds are constructed here).
usage: space_count.py SIZE MESH OUT_JSON [ANCHOR_PLAN_JSON]   SIZE: S of the Llama-3-8B layer (32768) | small (README §2's
small instance); MESH: flat8 | 2x4 | 4x2
ANCHOR_PLAN_JSON: a plan whose search_stats.fused_windows are added as windows (the anchor's round-2 problem)."""
import json
import sys
import time
from collections import defaultdict

from autokernel.mesh import candidates as C
from autokernel.mesh.egraph import optional_residents, value_sources
from autokernel.mesh.extract import _bind_output_aliases, expand
from autokernel.mesh.frag import LAMPORT_IMPLS, KernelContract, _serial_base, _serial_library, _step_work, edge_program, \
    op_frag, xfer_frag
from autokernel.mesh.ir import Illegal, Layout, S, Unsupported, replicated
from autokernel.mesh.schedule import Realization, order
from autokernel.mesh.steps import StepReal, _check_library_folds, derive_steps
from autokernel.mesh.transfer import derive_transfer
from autokernel.price import machine as PM
from autokernel.price.serial import _causal_step_uses_shape
from autokernel.runtime.dispatch import _cp_flash_fits, _saved_library_op, capable_impls
from autokernel.search.boundary import Sources, _exported, _n_dots, _window, boundary_specs, joint_tilings
from autokernel.search.caps import STREAM_CHUNKS, caps, edge_layout, legal, limit_op, mode_cap, source_matches
from autokernel.search.space import D_MAX, MERGE_SITES, REALIZATIONS, SERIAL_ROUTES, STEP_MOVERS
from autokernel.search.windows import single_op_windows, window_anchor
from autokernel.workloads.llama_torch import build_layer

MESHES = {"flat8": (("u", 8),), "2x4": (("a", 2), ("b", 4)), "4x2": (("a", 4), ("b", 2))}
SEQ = "s"                         # the sequence axis of X0 (workloads/registry.SEQ_AXIS)
SMALL = dict(hidden_size=256, num_attention_heads=8, num_key_value_heads=2, intermediate_size=512,
             max_position_embeddings=256)


def config(size):
    """SIZE argument -> the build_layer config override (llama_torch.CONFIG is Llama-3-8B)"""
    return SMALL if size == "small" else dict(max_position_embeddings=int(size))


def contract(g, t):
    """the study's I/O contract: a tensor holding the sequence axis block-sharded over every mesh dim, else replicated"""
    if SEQ not in g.tensors[t].axes:
        return replicated(g, t)
    return Layout(t, "mesh", tuple((u, S(SEQ)) for u in g.mesh.names))


def graph(cfg, mesh):
    g0 = build_layer(cfg, 1, mesh, 1)
    fixed = {t: contract(g0, t) for t in g0.inputs}
    outputs = {t: contract(g0, t) for t in g0.outputs}
    return g0, _bind_output_aliases(expand(g0), outputs), fixed, outputs


def ancestors(g, op_names):
    """ops whose outputs reach any of op_names (through every e-graph value source), op_names included"""
    seen, stack = set(op_names), list(op_names)
    while stack:
        for t in g.op_by_name(stack.pop()).inputs:
            for v in value_sources(g, t):
                p = g.producer(v)
                if p is not None and p.name not in seen:
                    seen.add(p.name)
                    stack.append(p.name)
    return seen


def cases(g, seq):
    """C2 / C3 / C4 by the residual structure: the graph output's op adds H (the residual sum after attention) to the
    MLP branch; H is the operand whose producer is an ancestor of the other operand's.  C2 = H's ancestors, C3 = the
    rest, C4 = every op.  Returns ({case: [op in segment order]}, H)."""
    def producers(t):
        return [g.producer(v).name for v in value_sources(g, t) if g.producer(v) is not None]
    out_op = g.op_by_name(producers(g.outputs[0])[0])
    prods = [producers(t) for t in out_op.inputs]
    anc = [ancestors(g, ps) for ps in prods]
    h_idx = next(i for i in range(len(prods)) if all(set(prods[i]) <= anc[j] for j in range(len(prods)) if j != i))
    H = out_op.inputs[h_idx]
    c2 = anc[h_idx]
    return ({"C2": [n for n in seq if n in c2], "C3": [n for n in seq if n not in c2], "C4": list(seq)}, H)


def alternative_ops(g):
    """ops an extraction choice can leave out: the producers of a class with several sources (e-graph alternatives or
    a resident), and, to a fixpoint, ops whose outputs only such ops read (and no required class or graph output)"""
    ex = g.extraction
    cls = {v: c for c, vs in ex.sources.items() for v in vs}
    alt = {g.producer(v).name for vs in ex.sources.values() if len(vs) > 1 for v in vs if g.producer(v) is not None}
    readers = defaultdict(set)
    for op in g.ops:
        for t in op.inputs:
            readers[t].add(op.name)
    keep = set(ex.required) | set(g.outputs) | {c for t in g.outputs for c in value_sources(g, t)}
    changed = True
    while changed:
        changed = False
        for op in g.ops:
            classes = {cls.get(o, o) for o in op.outputs}
            if op.name in alt or classes & keep or set(op.outputs) & keep:
                continue
            if all(readers[c] and readers[c] <= alt for c in classes):
                alt.add(op.name)
                changed = True
    return alt


def signature(t, merge="", moves=False):
    """the structural signature of one candidate (README §3 signature.py, knob values dropped): per mesh dim the bound
    axis (Dist dropped), the deferred-partial dims, the time loop (axis, dims; chunks and Dist dropped), whether partials
    rotate with the loop (owner_acc / carry) or wait for a collective, whether the kernel absorbs a move"""
    ser = t.mesh_serial
    return (tuple((u, a) for u, a, _ in t.map), tuple(u for u, _ in t.accept_partial),
            (ser[0], tuple(ser[2])) if ser else None, merge, moves)


def add_ins(ins, layouts, n, modes=None):
    """n candidates read each tensor of `layouts` in that layout (and boundary mode): ins[tensor][(layout, mode)]"""
    for x, lay in layouts.items():
        ins[x].setdefault((str(lay), (modes or {}).get(x, "")), [lay, 0])[1] += n


def library_rows(g, m, op, plain, row, ins, outs, sigs):
    rows = [k for k in caps(impl="lib", gates=REALIZATIONS) if legal(k)]
    for t in plain:
        try:
            frag = op_frag(g, (op.name,), {op.name: t}, {})
        except Illegal:
            continue
        row["lib_frags"] += 1
        n = len(capable_impls(g, op, t))
        if (frag.body.impl in ("cudnn", "cp_cudnn") and op.spec.get("causal")
                and "regions" not in dict(frag.body.args) and _cp_flash_fits(g, op, t, m.name)):
            n += 1
        row["lib"] += n
        f_ins = {p.tensor: p.layout for p in frag.ins}
        f_outs = {p.tensor: p.layout for p in frag.outs}
        add_ins(ins, f_ins, n)
        for x, lay in f_outs.items():
            outs[x][str(lay)] = lay
        sigs.add(signature(t))
        lop = _saved_library_op(g, op, frag)
        o = lop.outputs[0]
        for cap in (k for k in rows if k.pattern == "reduce_scatter"):
            lay2 = edge_layout(g, cap, o, f_outs.get(o)) if o in f_outs else None
            if lay2 is None or limit_op(g, cap, lop, o):
                continue
            for ch in (STREAM_CHUNKS if cap.chunked else (1,)):
                try:
                    edge = edge_program(g, o, f_outs[o], lay2, Realization(cap.realization, chunks=ch), ch,
                                        KernelContract(cap.impl, g.tensors[o].axes, "rows", 1, 1))
                    _step_work(g, frag, edge)
                except Illegal:
                    continue
                row["edge"] += 1
                add_ins(ins, f_ins, 1)
                outs[o][str(lay2)] = lay2
                sigs.add(signature(t, moves=True))
        t0 = lop.inputs[0]
        usable = [k for k in rows if k.pattern == "all_gather" and t0 in f_ins
                  and edge_layout(g, k, t0, f_ins[t0]) is not None and not limit_op(g, k, lop, t0)]
        for ch in STREAM_CHUNKS:
            for cap in usable:
                src = edge_layout(g, cap, t0, f_ins[t0])
                try:
                    edge = edge_program(g, t0, src, f_ins[t0], Realization(cap.realization, chunks=ch), ch,
                                        KernelContract("lib", g.tensors[t0].axes, "rows"))
                    _step_work(g, frag, edge)
                except Illegal:
                    continue
                row["edge"] += 1
                add_ins(ins, f_ins, 1, {t0: cap.mode_str(ch)})
                sigs.add(signature(t, moves=True))


def serial_rows(g, m, op, serial, row, ins, outs, sigs):
    """search/serial_cands.serial_candidates without serial_time / the prunes: one candidate per (site, route, mover)
    whose fragment constructs, times {library, flash, carried}"""
    for t in serial:
        try:
            sp = derive_steps(g, op, t)
        except Illegal:
            continue
        row["serial_legal"] += 1
        try:
            leaf, impl = _serial_library(g, op)
        except Unsupported:
            leaf, impl = op, None
        has_partial = any(r == "partial" for r in sp.out_rule.values())
        sites = MERGE_SITES if has_partial else ("collective",)
        movers = STEP_MOVERS if (sp.arrive or has_partial) else ("ce",)
        regional = impl is not None and _causal_step_uses_shape(g, leaf, sp, impl)
        flash = impl == "cudnn" and regional and _cp_flash_fits(g, leaf, t.base(), m.name)
        rules = set(sp.out_rule.values())
        for site in sites:
            library = impl is not None
            if library:
                try:
                    _check_library_folds(g, leaf, sp, site)
                except Illegal:
                    library = False
            # serial.carried_spec's structural conditions (its kernel construction is priced, not run here)
            carried = (not _n_dots(g, op) and all(g.tensors[x].dtype == "bf16" for x in op.inputs)
                       and (rules == {"accumulate"} or (rules == {"partial"} and site == "carry")))
            for route in SERIAL_ROUTES:
                for mv in movers:
                    try:
                        frag = _serial_base(g, leaf, t, StepReal(route, site), mv, impl or "lib")
                    except Illegal:
                        continue
                    n = int(library) + int(library and flash) + int(carried)
                    row["serial"] += n
                    if n:
                        add_ins(ins, {p.tensor: p.layout for p in frag.ins}, n)
                        for p in frag.outs:
                            outs[p.tensor][str(p.layout)] = p.layout
                        sigs.add(signature(t, merge=("rotate" if has_partial and site != "collective" else "")))


def gen_rows(g, m, w, src, row, ins, outs, sigs):
    for tl in joint_tilings(g, w):
        row["pairs"] += 1
        for k in boundary_specs(g, m, w, tl, src):
            row["kappas"] += 1
            add_ins(ins, k.ins, 1, k.modes)
            for x, lay in k.outs.items():
                outs[x][str(lay)] = lay
            if len(w.ops) == 1:
                sigs.add(signature(tl[w.ops[0]], moves=bool(k.modes)))


def view_kinds(tr, materialize):
    """search/mesh_problem._view_xfers: ident, or ident / lib copy for a slice or embed (lib only when materialized)"""
    if tr.pattern == "slice" or tr.embed or (materialize and tr.src.per_unit != tr.dst.per_unit):
        return 1 if materialize else 2
    return 1


def plain_reals(g, rs, p_seg, land, src, dst, forced=False):
    """realizations _plain_xfers / _view_xfers offer for one legal transfer landing by segment `land`"""
    if rs.identity:
        return view_kinds(rs, forced)
    n = 1                                                              # lib
    n += sum(1 for dd in range(1, D_MAX + 1) if land - dd >= 0 and not (p_seg >= 0 and land - dd <= p_seg))
    for kind in LAMPORT_IMPLS:                                         # problem.lamport_ag_xfers
        try:
            xfer_frag(g, rs.tensor, src, dst, Realization(kind), -1, (0,), ("fwd",))
            n += 1
        except Illegal:
            pass
    return n


def main():
    size, mesh_name, out_path = sys.argv[1], sys.argv[2], sys.argv[3]
    seq_len = config(size)["max_position_embeddings"]
    anchor = sys.argv[4] if len(sys.argv) > 4 else None
    t0 = time.time()
    g0, g, fixed, outputs = graph(config(size), MESHES[mesh_name])
    m, _ = PM.load("h100x8")
    seq = order(g)
    pos = {n: i for i, n in enumerate(seq)}
    case_ops, H = cases(g, seq)
    t_trace = time.time() - t0
    windows = single_op_windows(g, seq, max_dots=0)
    fused = json.load(open(anchor))["search_stats"]["fused_windows"] if anchor else []
    for names in fused:
        ops = [g.op_by_name(n) for n in names]
        windows.append(_window(g, ops, _exported(g, tuple(names)), sum(_n_dots(g, op) for op in ops)))
    src = Sources(g, fixed)
    # ---- per op
    ops_rows, ins, outs, sigs = {}, {}, {}, {}
    for n in seq:
        op = g.op_by_name(n)
        tl = C.tilings(g, op, serial=True)
        plain = [t for t in tl if not t.mesh_serial]
        serial = [t for t in tl if t.mesh_serial]
        row = dict(op=n, kind=op.kind, seg=pos[n], n_dots=_n_dots(g, op), maps=len(plain), serial_tilings=len(serial),
                   lib_frags=0, lib=0, edge=0, serial_legal=0, serial=0, pairs=0, kappas=0,
                   describe=[t.describe() for t in tl])
        ins[n], outs[n], sigs[n] = defaultdict(dict), defaultdict(dict), set()
        library_rows(g, m, op, plain, row, ins[n], outs[n], sigs[n])
        serial_rows(g, m, op, serial, row, ins[n], outs[n], sigs[n])
        ops_rows[n] = row
    for w in windows:
        n = w.ops[0]
        row = ops_rows[n] if len(w.ops) == 1 else ops_rows.setdefault("+".join(w.ops), dict(
            op="+".join(w.ops), kind="window", members=list(w.ops), pairs=0, kappas=0,
            seg=pos[window_anchor(g, w.ops, seq)]))
        if len(w.ops) > 1:
            ins.setdefault(row["op"], defaultdict(dict))
            outs.setdefault(row["op"], defaultdict(dict))
            sigs.setdefault(row["op"], set())
        gen_rows(g, m, w, src, row, ins[row["op"]], outs[row["op"]], sigs[row["op"]])
    optional = alternative_ops(g)
    for n, row in ops_rows.items():
        row["cands"] = row.get("lib", 0) + row.get("edge", 0) + row.get("serial", 0) + row["kappas"]
        row["signatures"] = len(sigs[n])
        row["signature_list"] = sorted(map(repr, sigs[n]))
        row["optional"] = n in optional
    for row in [r for r in ops_rows.values() if r["kind"] == "window"]:
        for n in row["members"]:
            ops_rows[n]["window_cands"] = ops_rows[n].get("window_cands", 0) + row["cands"]
    t_ops = time.time() - t0 - t_trace
    # ---- per need: (tensor, consumer layout key) with the segments of its consumers
    def producer_of(row_name):
        return ops_rows[row_name].get("members", [row_name])
    out = dict(S=seq_len, size=size, mesh=mesh_name, ops_traced=len(g0.ops), ops_extracted=len(g.ops), H=H,
               segments=len(seq), windows=len(windows), fused_windows=len(fused), cases=case_ops, op_rows=ops_rows, cases_totals={})
    residents = {w: C.resident_layouts(g, w) for w in g.params}
    out["residents"] = {w: len(lays) for w, lays in residents.items()}
    out["optional_residents"] = sorted(optional_residents(g))
    for case, names in case_ops.items():
        members = set(names)
        boundary_in = {H: (contract(g, H), -1)} if case == "C3" else {}
        # search/mesh_problem._needs / _refresh_transfers without prices: needs keyed (tensor, layout, mode) with their
        # consumers' segments; origins (layout, segment) of every producing candidate; second-hop views between needs
        needs = {}
        for rn, row in ops_rows.items():
            if not set(producer_of(rn)) <= members:
                continue
            for t, keys in ins[rn].items():
                for (lay_s, mode), (lay, cnt) in keys.items():
                    d = needs.setdefault((t, lay_s, mode), [lay, defaultdict(int), False])
                    d[1][row["seg"]] += cnt
        for t in [H if case == "C2" else g.outputs[0]]:
            d = needs.setdefault((t, str(contract(g, t)), ""), [contract(g, t), defaultdict(int), False])
            d[1][len(seq) - 1] += 0
            d[2] = True
        origins = {}

        def sources_of(t):
            if t in origins:
                return origins[t]
            res = {}
            for v in value_sources(g, t):
                p = g.producer(v)
                if v in residents:
                    res.update(((str(lay), -1), lay) for lay in residents[v])
                elif v in boundary_in:
                    res[(str(boundary_in[v][0]), -1)] = boundary_in[v][0]
                elif p is None:
                    res[(str(fixed[v]), -1)] = fixed[v]
                elif p.name in members:
                    for rn, row in ops_rows.items():
                        if p.name in producer_of(rn) and v in outs[rn]:
                            res.update(((k, row["seg"]), lay) for k, lay in outs[rn][v].items())
            origins[t] = [(lay, seg) for (_, seg), lay in res.items()]
            return origins[t]
        views, incoming = defaultdict(list), defaultdict(list)
        by_tensor = defaultdict(list)
        for key in needs:
            if not key[2]:
                by_tensor[key[0]].append(key)
        for key, (dst, _, _) in needs.items():
            if key[2]:
                continue
            for other in by_tensor[key[0]]:
                if other == key:
                    continue
                try:
                    tr = derive_transfer(g, key[0], needs[other][0], dst)
                except Illegal:
                    continue
                if tr.pattern in ("slice", "embed"):
                    views[other].append(key)
                    incoming[key].append(tr)
        lp_memo = {}

        def landing_points(key):
            if key not in lp_memo:
                pts = set(needs[key][1])
                for child in views[key]:
                    pts |= landing_points(child)
                lp_memo[key] = pts
            return lp_memo[key]
        memo = {}

        def reals(t, src_lay, p_seg, dst, mode, land, forced=False):
            """realizations of one (source, destination) pair landing by `land`; None when the pair is illegal"""
            key = (t, str(src_lay), p_seg, str(dst), mode, land, forced)
            if key not in memo:
                if land < p_seg:
                    memo[key] = None
                elif mode:
                    memo[key] = 1 if source_matches(g, mode_cap(mode.partition(":")[0]), t, src_lay) else None
                else:
                    try:
                        rs = derive_transfer(g, t, src_lay, dst)
                        memo[key] = plain_reals(g, rs, p_seg, land, src_lay, dst, forced)
                    except Illegal:
                        memo[key] = None
            return memo[key]
        n_xfers = n_pairs = n_legal = n_second = 0
        # MILP rows that follow from the needs (search/milp.py): reader <= need per consumer candidate, need <= sum of
        # readers and satisfy per need, landing per consumer candidate at a non-last segment of a need
        reader_rows = sum(c for _, segs, _ in needs.values() for c in segs.values())
        land_rows = sum(c for _, segs, _ in needs.values() if len(segs) > 1 for s_, c in segs.items() if s_ < max(segs))
        for key, (dst, segs, forced) in needs.items():
            t, _, mode = key
            lands = sorted(x for x in landing_points(key) if x <= max(segs))
            for src_lay, p_seg in sources_of(t):
                n_pairs += 1
                rr = [reals(t, src_lay, p_seg, dst, mode, land, forced) for land in lands]
                if any(r is not None for r in rr):
                    n_legal += 1
                n_xfers += sum(r for r in rr if r is not None)
            for tr in incoming[key]:
                n_second += len(lands) * view_kinds(tr, forced)
        # per edge (a candidate row's input): destination layouts, sources, legal pairs, the largest realization count
        edges = {}
        for rn in ops_rows:
            mem = producer_of(rn)
            if not set(mem) <= members:
                continue
            for t, keys in ins[rn].items():
                srcs = sources_of(t)
                rs_ = [reals(t, sl, ps, lay, mode, ops_rows[rn]["seg"]) for (_, mode), (lay, _) in keys.items()
                       for sl, ps in srcs]
                legal_r = [r for r in rs_ if r is not None]
                edges[f"{t}->{rn}"] = dict(dst=len(keys), src=len(srcs), legal=len(legal_r),
                                           rmax=max(legal_r, default=0),
                                           params=[v for v in value_sources(g, t) if v in residents])
        out["edges_" + case] = edges
        cand_rows = [r for r in ops_rows.values() if set(producer_of(r["op"])) <= members]
        out["cases_totals"][case] = dict(
            ops=len(names), cands=sum(r["cands"] for r in cand_rows), needs=len(needs), src_dst_pairs=n_pairs,
            legal_pairs=n_legal, xfers_first_hop=n_xfers, xfers_views=n_second, xfers=n_xfers + n_second,
            reader_rows=reader_rows, landing_rows=land_rows,
            residents=sum(len(residents[w]) for w in residents
                          if any(w in value_sources(g, x) for n in names for x in g.op_by_name(n).inputs)))
    out["secs"] = dict(trace_extract=t_trace, ops=t_ops, total=time.time() - t0)
    json.dump(out, open(out_path, "w"), indent=1, default=str)
    print(json.dumps(dict(mesh=mesh_name, S=seq_len, ops=len(g.ops), windows=len(windows),
                          totals=out["cases_totals"], secs=out["secs"]), indent=1))


if __name__ == "__main__":
    main()
