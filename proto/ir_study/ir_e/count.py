"""IR E: e-graph size, extraction ILP size and space size per case x mesh, from the rules' local counts (no e-graph is
built).  Formulas and their derivation: NOTES.md sections 4 and 11.4.  Every case is counted three ways: `spec` (G' = G:
the specification's ops only), `egraph` (every alternative of the algebraic e-graph, and every resident parameter as a
leaf alternative of its class) and `egraph+S` (`egraph` with rule S, the extension for packed projections).
Usage: python count.py small|full OUT.json [CASE ...] (default C2 C3 C4; prints the tables)."""
from __future__ import annotations

import dataclasses
import json
import math
import sys

from proto.ir_study.common.cases import MESHES, case, leaves
from proto.ir_study.ir_e import rules as RU
from proto.ir_study.ir_e.tile import atoms, computed

BOUNDS = {"full": dict(levels=2), "L1": dict(levels=1), "L1-noloc": dict(levels=1, locals_=()),
          "L0-noloc": dict(levels=0, locals_=())}


def _split_atoms(op, y):
    """where-predicate: some atom splits a contract axis of output y"""
    K = set(op.out_contract(y))
    return lambda sigma, spec: any(s in K for s in sigma)


def _chain(op, y):
    """where-predicate: a level rotates over exactly the atoms that split y's contract axes"""
    K = set(op.out_contract(y))

    def ok(sigma, spec):
        F = tuple(k for k, s in enumerate(sigma) if s in K)
        return bool(F) and any(kd[0] == "r" and tuple(kd[1]) == F for _, kd in spec)
    return ok


def _spmd(mesh):
    """where-predicate of the SPMD sub-space: every mesh dim's atoms on one axis (or none), no time level"""
    dims = atoms(mesh)
    return lambda sigma, spec: not spec and all(len({sigma[k] for k in range(len(dims)) if dims[k] == u}) == 1
                                                for u, _ in mesh)


def per_op(cs, nbits, rule_s=False):
    g, out = cs.g, {}
    for o in cs.ops:
        op = g.op_by_name(o)
        S = dict(rule_s=rule_s)
        r = {b: RU.count_tilings(g, op, nbits, **kw, **S) for b, kw in BOUNDS.items()}
        r["inputs"] = len(dict.fromkeys(op.inputs))
        r["split"] = {b: {cs.class_of[y]: RU.count_tilings(g, op, nbits, **kw, where=_split_atoms(op, y), **S)
                          for y in op.outputs} for b, kw in BOUNDS.items()}
        r["chain"] = {b: {cs.class_of[y]: RU.count_tilings(g, op, nbits, **kw, where=_chain(op, y), **S)
                          for y in op.outputs} for b, kw in BOUNDS.items()}
        r["spmd"] = {str(m): RU.count_tilings(g, op, nbits, 0, (), where=_spmd(m), **S) for m in MESHES}
        r["sigs"] = {str(m): RU.count_sigs(g, op, m, rule_s) for m in MESHES}
        out[o] = r
    return out


def _tensors(cs):
    g = cs.g
    made = {cs.class_of[y] for o in cs.ops for y in g.op_by_name(o).outputs}
    return sorted(made | set(cs.inputs) | {x for o in cs.ops for x in g.op_by_name(o).inputs})


def per_tensor(cs, nbits, rule_s=False):
    g, out = cs.g, {}
    for t in _tensors(cs):
        axes = leaves(g, t)
        out[t] = dict(P={b: RU.count_placements(g, axes, nbits, kw.get("locals_", RU.LOCALS), rule_s)
                         for b, kw in BOUNDS.items()},
                      S={b: RU.count_streams(g, axes, nbits, **kw, rule_s=rule_s) for b, kw in BOUNDS.items()})
    return out


def spec_case(cs):
    """the case under G' = G: the ops the specification computes, no alternative, no resident choice"""
    keep = set(computed(cs, cs.choice))
    return dataclasses.replace(cs, ops=tuple(o for o in cs.ops if o in keep),
                               alternatives={c: (n,) for c, n in cs.choice.items() if n in keep})


def totals(cs, ops, ten, mesh, bound="full"):
    """the e-graph and ILP sizes (upper bounds where stated) and the log10 space sizes of case cs on mesh; ops / ten
    may hold more ops / tensors than cs (only cs's are counted)"""
    g = cs.g
    ten = {t: ten[t] for t in _tensors(cs)}
    prod = {}
    for o in cs.ops:
        for y in g.op_by_name(o).outputs:
            prod.setdefault(cs.class_of[y], []).append((o, y))
    readers = {}
    for o in cs.ops:
        for x in dict.fromkeys(g.op_by_name(o).inputs):
            readers.setdefault(x, []).append(o)
    # a class with a resident parameter (the e-graph's static precomputation / packed weights) may start resident:
    # one leaf node per placement of the class, an alternative to its producers
    resident = [c for c in prod if c in g.extraction.residents]
    timed = BOUNDS[bound]["levels"] > 0         # in-loop reduce / chain collects exist only with time levels
    op_nodes = sum(ops[o][bound] for o in cs.ops)
    # collect nodes: local per op node and output, reduce to every placement of the output when a contract axis is
    # split over atoms, chain when a level rotates over exactly those atoms (the last two only with time levels)
    collect = sum(ops[o][bound] + timed * (ops[o]["split"][bound][c] * ten[c]["P"][bound] + ops[o]["chain"][bound][c])
                  for c, ps in prod.items() for o, _ in ps)
    vclass = {t: ten[t]["P"][bound] + sum(ops[o]["split"][bound][t] for o, _ in prod.get(t, ())) for t in ten}
    sclass = {t: min(ten[t]["S"][bound], sum(ops[o][bound] for o in readers.get(t, ()))) for t in ten}
    supply = sum(3 * sclass[t] * vclass[t] for t in ten if t in readers)
    shared = sum(ops[o][bound] for t, ps in prod.items() for o, _ in ps if t in readers)
    leaf = sum(ten[t]["P"][bound] for t in ten if t in cs.params) + len(cs.inputs) \
        + sum(ten[c]["P"][bound] for c in resident)
    nodes = op_nodes + collect + supply + shared + leaf
    classes = sum(vclass[t] + sclass[t] for t in ten)
    alt = [c for c, ps in prod.items() if len({p for p, _ in ps}) > 1 or c in resident]    # G' rows: one producer
    rows = sum(ops[o][bound] * ops[o]["inputs"] for o in cs.ops) + collect + supply + shared + len(cs.ops) \
        + len(alt) + len(cs.outputs)
    optional = {o for c in alt for o, _ in prod[c]}
    k = {o: ops[o][bound] + sum(ops[o]["split"][bound][cs.class_of[y]] * ten[cs.class_of[y]]["P"][bound]
                                + ops[o]["chain"][bound][cs.class_of[y]] for y in g.op_by_name(o).outputs) * timed
         for o in cs.ops}
    edges = sum(len(r) for r in readers.values())
    m = str(mesh)
    return dict(
        op_nodes=op_nodes, collect_nodes=collect, supply_nodes_ub=supply, shared_nodes_ub=shared, leaf_nodes=leaf,
        nodes_ub=nodes, classes_ub=classes, ilp_vars_ub=nodes, ilp_rows_ub=rows,
        log10_plans_ub=sum(math.log10(k[o] + (o in optional)) for o in cs.ops) + edges * math.log10(3)
        + sum(math.log10(ten[w]["P"][bound]) for w in cs.params if w in ten)
        + sum(math.log10(ten[c]["P"][bound]) for c in resident),
        log10_sigs_ub=sum(math.log10(ops[o]["sigs"][m] + (o in optional)) for o in cs.ops),
        log10_sigs_edges_ub=sum(math.log10(ops[o]["sigs"][m] + (o in optional)) for o in cs.ops)
        + edges * math.log10(2),
        spmd_op_nodes=sum(ops[o]["spmd"][m] for o in cs.ops),
        n_ops=len(cs.ops), n_tensors=len(ten), n_edges=edges, n_resident=len(resident), n_alt=len(alt),
        n_optional=len(optional))


def main(size, path, names):
    nbits = len(atoms(MESHES[0]))
    assert all(len(atoms(m)) == nbits for m in MESHES)       # 3 atoms on every mesh: the op-node space is the same
    res = {}
    for cn in names:
        cs = case(cn, size)
        base = (per_op(cs, nbits), per_tensor(cs, nbits))
        withs = (per_op(cs, nbits, True), per_tensor(cs, nbits, True))
        res[cn] = {}
        for label, c, (ops, ten) in (("spec", spec_case(cs), base), ("egraph", cs, base), ("egraph+S", cs, withs)):
            res[cn][label] = dict(totals={str(m): {b: totals(c, ops, ten, m, b) for b in BOUNDS} for m in MESHES})
        res[cn]["ops"], res[cn]["tensors"] = base
        res[cn]["ops_S"] = {o: r for o, r in withs[0].items() if r != base[0][o]}
        res[cn]["tensors_S"] = {t: r for t, r in withs[1].items() if r != base[1][t]}
    json.dump(res, open(path, "w"), indent=1, default=str)
    for cn, r in res.items():
        for label in ("spec", "egraph", "egraph+S"):
            for m, tb in r[label]["totals"].items():
                for b, x in tb.items():
                    print(cn, label, m, b, " ".join(f"{k}={v:.3g}" if isinstance(v, float) else f"{k}={v:.4g}"
                                                    for k, v in x.items()))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3:] or ("C2", "C3", "C4"))
