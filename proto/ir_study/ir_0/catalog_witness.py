"""IR-0 representability of the expert families: for each family a witness plan written in the current representation
(one mesh Tiling per op of the declared cut G' = G, one resident layout per parameter), checked with the real
functions of autokernel (imported, not modified):
  - every tiling is a point of the space: a member of mesh/candidates.tilings(g, op, serial=True);
  - every edge (producer layout -> consumer layout, the I/O contract included) is a legal derived transfer
    (mesh/transfer.derive_transfer), reported with its pattern.
Nothing is priced, no problem is built.  The witnesses are assigned by structural rules over the traced graph (the
evaluation side of the study; the search itself never sees them):
  s   the sequence axis of X0;  h the attention's head axis (an iteration axis of the attention present in Q, K and V,
  not its query / key axis, not inner, at least MIN_AXIS);  f the contraction axis of the MLP's last GEMM.
  SP       every op: s on every mesh dim
  CP-*     every op s on every dim; the attention: Ulysses h | ring s + serial s_k (block / zigzag) | AG-KV s with K, V
           replicated | pass-Q s_k + serial s (partials merged at their owner) | USP {dim0: s, dim1: h} + serial s_k
           along dim0 (and the swapped variant)
  TP+SP    ops iterating h: h; ops iterating f: f; the others s (Megatron sequence parallel)
  async TP TP+SP whose GEMMs also run a serial loop over s along every dim (streamed gather into the QKV / gate / up
           GEMMs; pushed reduce-scatter out of the O / down GEMMs, partials merged at their owner)
  FSDP     every op s; every parameter resident sharded on every dim (gathered before use)
  MERCURY  (the study README's reading) the USP attention + a serial loop over the contraction axis of every GEMM
           along the ring dim
usage: catalog_witness.py SIZE MESH   SIZE: full (S 32768, Llama-3-8B) | small (README §2's small instance)"""
import sys
from collections import Counter

from autokernel.mesh import candidates as C
from autokernel.mesh.egraph import value_sources
from autokernel.mesh.ir import BLOCK, INNER, ZIGZAG, Illegal, Tiling, check_tiling, layout_of
from autokernel.mesh.schedule import order
from autokernel.mesh.transfer import derive_transfer

sys.path.insert(0, __file__.rsplit("/", 1)[0])
from space_count import MESHES, cases, config, contract, graph  # noqa: E402

def axes(g, ops):
    att = next(o for o in ops if o.kind == "attention")
    q, k = att.spec["query_axis"], att.spec["key_axis"]
    qkv = att.inputs[:3]
    # (the largest such axis; an axis under MIN_AXIS stays in the witness so that the rule rejecting it is reported)
    h = max((a for a in att.iter_axes if a not in (q, k) and not g.axes[a].has(INNER)
             and all(g.tensor_axis_containing(t, a, att)[0] is not None for t in qkv)), key=lambda a: g.axes[a].size)
    out = g.op_by_name(next(g.producer(v).name for v in value_sources(g, g.outputs[0])))
    gemms = [o for o in ops if o.kind == "einsum" and any(x in g.params for x in o.inputs)]
    mlp_out = next(o for o in gemms if any(set(value_sources(g, t)) & set(o.outputs) for t in out.inputs))
    return att, q, k, h, mlp_out.contract_axes[0], gemms


def tiling(op, per_dim, serial=(), dist=None):
    """per_dim: ((unit, axis), ...); dist: axis -> Dist (default Block)"""
    mp = tuple(sorted((u, a, (dist or {}).get(a, BLOCK)) for u, a in per_dim if a is not None))
    return Tiling("mesh", op.name, mp, serial)


def witness(g, family, ops, att, q, k, h, f, gemms):
    """op -> (Tiling, merge site); resident layout rule"""
    dims = g.mesh.names
    every = tuple(dims)

    def on_all(op, a):
        return tiling(op, [(u, a) for u in dims])
    plan, shard_params = {}, family == "FSDP"
    for op in ops:
        it = set(op.iter_axes)
        if family in ("TP+SP", "async TP") and (h in it or f in it):
            a = h if h in it else f
            t = on_all(op, a)
            if family == "async TP" and op in gemms:
                contracting = a in op.contract_axes
                t = Tiling("mesh", op.name, t.map, ((q, 1, every, BLOCK),))
                plan[op.name] = (t, "owner_acc" if contracting else None)
                continue
            plan[op.name] = (t, None)
            continue
        plan[op.name] = (on_all(op, "s"), None)
    a = att
    if family == "Ulysses":
        plan[a.name] = (on_all(a, h), None)
    elif family == "ring block":
        plan[a.name] = (Tiling("mesh", a.name, on_all(a, q).map, ((k, 1, every, BLOCK),)), None)
    elif family == "ring zigzag":
        plan[a.name] = (Tiling("mesh", a.name, tiling(a, [(u, q) for u in dims], dist={q: ZIGZAG}).map,
                               ((k, 1, every, ZIGZAG),)), None)
    elif family == "AG-KV":
        plan[a.name] = (on_all(a, q), None)
    elif family == "pass-Q":
        plan[a.name] = (Tiling("mesh", a.name, on_all(a, k).map, ((q, 1, every, BLOCK),)), "owner_acc")
    elif family in ("USP", "USP swapped", "MERCURY", "MERCURY swapped"):
        ring, hp = (dims[0], dims[1]) if "swapped" not in family else (dims[1], dims[0])
        plan[a.name] = (Tiling("mesh", a.name, tiling(a, [(ring, q), (hp, h)]).map, ((k, 1, (ring,), BLOCK),)), None)
        if family.startswith("MERCURY"):
            # the head-parallel x context-parallel layout on every op of the attention block (ops iterating h), and on
            # its GEMMs a serial loop (shift) over a contraction axis along the ring dim where one is in the space
            for op in ops:
                if h not in op.iter_axes or op is a:
                    continue
                mp = tiling(op, [(ring, q), (hp, h)]).map
                space = set(C.tilings(g, op, serial=True))
                shifts = [Tiling("mesh", op.name, mp, ((r, 1, (ring,), BLOCK),)) for r in op.contract_axes]
                shifts = [t for t in shifts if t in space] if op in gemms else []
                plan[op.name] = (shifts[0] if shifts else Tiling("mesh", op.name, mp), None)
    return plan, shard_params


def resident(g, w, shard):
    lays = C.resident_layouts(g, w)
    if not shard:
        return next(l for l in lays if all(st.kind == "R" for _, st in l.per_unit))
    full = [l for l in lays if all(st.kind == "S" for _, st in l.per_unit)
            and len({st.axis for _, st in l.per_unit}) == 1]
    return full[0] if full else next(l for l in lays if any(st.kind == "S" for _, st in l.per_unit))


def why_not(g, op, t):
    """the rule rejecting a tiling: mesh/candidates (MIN_AXIS, divisibility) or mesh/ir.check_tiling / steps"""
    from autokernel.mesh.steps import derive_steps
    for u, a, _ in t.map:
        if g.axes[a].size < C.MIN_AXIS:
            return f"axis {a} ({g.axes[a].size}) < MIN_AXIS {C.MIN_AXIS} (mesh/candidates.py:13, :28)"
        if g.axes[a].size % g.mesh.size(u):
            return f"axis {a} ({g.axes[a].size}) not divisible by {u} ({g.mesh.size(u)})"
    try:
        check_tiling(g, t)
        if t.mesh_serial:
            derive_steps(g, op, t)
    except Illegal as e:
        return f"{type(e).__name__}: {e}"
    return "not enumerated"


def check(g, fixed, names, plan, shard, H, case):
    """(failures, tilings described, transfer patterns) of one witness on the ops `names`"""
    fails, pats, desc = [], Counter(), {}
    outs = {}
    for n in names:
        op = g.op_by_name(n)
        t, site = plan[n]
        desc[n] = t.describe() + (f" [{site}]" if site else "")
        if t not in set(C.tilings(g, op, serial=True)):
            fails.append(f"{n}: {t.describe()} not in mesh/candidates.tilings: {why_not(g, op, t)}")
            continue
        for o in op.outputs:
            try:
                outs[o] = layout_of(g, o, t, "out", merge_site=site)
            except Illegal as e:
                fails.append(f"{n}: output {o}: {e}")
    boundary = {H: contract(g, H)} if case == "C3" else {}
    member = set(names)
    for n in names:
        op = g.op_by_name(n)
        t, _ = plan[n]
        for x in op.inputs:
            try:
                dst = layout_of(g, x, t, "in", step=0)
            except Illegal as e:
                fails.append(f"{n}: input {x}: {e}")
                continue
            if x in g.params:
                src = resident(g, x, shard)
            elif x in boundary:
                src = boundary[x]
            elif x in fixed:
                src = fixed[x]
            else:
                prod = [v for v in value_sources(g, x) if g.producer(v) is not None and g.producer(v).name in member]
                if not prod:
                    continue
                src = outs.get(prod[0])
                if src is None:
                    continue
            try:
                pats[derive_transfer(g, x, src, dst).pattern] += 1
            except Illegal as e:
                fails.append(f"{n}: {x} {src} -> {dst}: {e}")
    for t in [H] if case == "C2" else [g.outputs[0]]:
        prod = [v for v in value_sources(g, t) if v in outs]
        if prod:
            try:
                pats[derive_transfer(g, t, outs[prod[0]], contract(g, t)).pattern] += 1
            except Illegal as e:
                fails.append(f"output {t}: {e}")
    return fails, desc, pats


FAMILIES = {"C2": ["Ulysses", "ring block", "ring zigzag", "AG-KV", "pass-Q", "USP", "USP swapped", "TP+SP",
                   "async TP", "FSDP", "MERCURY", "MERCURY swapped"],
            "C3": ["SP", "TP+SP", "async TP", "FSDP"],
            "C4": ["Ulysses", "ring block", "ring zigzag", "AG-KV", "pass-Q", "USP", "USP swapped", "TP+SP",
                   "async TP", "FSDP", "MERCURY", "MERCURY swapped"]}


def main():
    size, mesh_name = sys.argv[1], sys.argv[2]
    _, g, fixed, _ = graph(config("32768" if size == "full" else size), MESHES[mesh_name])
    seq = order(g)
    declared = [n for n in seq if n in g.extraction.declared]
    case_ops, H = cases(g, seq)
    ops = [g.op_by_name(n) for n in declared]
    att, q, k, h, f, gemms = axes(g, ops)
    print(f"== {size} {mesh_name}: declared ops {len(declared)} of {len(seq)}; s={q} ({g.axes[q].size}) s_k={k} h={h} "
          f"({g.axes[h].size}) f={f} ({g.axes[f].size}); GEMMs {[o.name for o in gemms]}; axes "
          f"{ {a: (x.size, x.parts) for a, x in g.axes.items() if x.parts or x.size < C.MIN_AXIS} }")
    for case, fams in FAMILIES.items():
        names = [n for n in declared if n in case_ops[case]]
        for fam in fams:
            if fam.startswith(("USP", "MERCURY")) and len(g.mesh.names) < 2:
                print(f"{case} {fam:16s} N/A (one mesh dim)")
                continue
            plan, shard = witness(g, fam, ops, att, q, k, h, f, gemms)
            fails, desc, pats = check(g, fixed, names, plan, shard, H, case)
            key = {n: d for n, d in desc.items() if n == att.name or g.op_by_name(n) in gemms}
            print(f"{case} {fam:16s} {'OK ' if not fails else 'NO '} transfers {dict(pats)}  key tilings {key}")
            for x in fails[:6]:
                print(f"      {x}")


if __name__ == "__main__":
    main()
