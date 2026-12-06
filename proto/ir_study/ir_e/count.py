"""IR E: e-graph size, extraction ILP size and space size per case x mesh, from the rules' local counts (no e-graph is
built).  Formulas and their derivation: NOTES.md section 4.  Usage: python count.py small|full OUT.json (prints the
tables)."""
from __future__ import annotations

import json
import math
import sys

from proto.ir_study.common.cases import MESHES, case, leaves
from proto.ir_study.ir_e import rules as RU
from proto.ir_study.ir_e.tile import atoms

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


def per_op(cs, nbits):
    g, out = cs.g, {}
    for o in cs.ops:
        op = g.op_by_name(o)
        r = {b: RU.count_tilings(g, op, nbits, **kw) for b, kw in BOUNDS.items()}
        r["inputs"] = len(dict.fromkeys(op.inputs))
        r["split"] = {b: {cs.class_of[y]: RU.count_tilings(g, op, nbits, **kw, where=_split_atoms(op, y))
                          for y in op.outputs} for b, kw in BOUNDS.items()}
        r["chain"] = {b: {cs.class_of[y]: RU.count_tilings(g, op, nbits, **kw, where=_chain(op, y))
                          for y in op.outputs} for b, kw in BOUNDS.items()}
        r["spmd"] = {str(m): RU.count_tilings(g, op, nbits, 0, (), where=_spmd(m)) for m in MESHES}
        r["sigs"] = {str(m): RU.count_sigs(g, op, m) for m in MESHES}
        out[o] = r
    return out


def per_tensor(cs, nbits):
    g, out = cs.g, {}
    made = {cs.class_of[y] for o in cs.ops for y in g.op_by_name(o).outputs}
    for t in sorted(made | set(cs.inputs) | {x for o in cs.ops for x in g.op_by_name(o).inputs}):
        axes = leaves(g, t)
        out[t] = dict(P={b: RU.count_placements(g, axes, nbits, kw.get("locals_", RU.LOCALS))
                         for b, kw in BOUNDS.items()},
                      S={b: RU.count_streams(g, axes, nbits, **kw) for b, kw in BOUNDS.items()})
    return out


def totals(cs, ops, ten, mesh, bound="full"):
    """the e-graph and ILP sizes (upper bounds where stated) and the log10 space sizes of case cs on mesh"""
    g = cs.g
    prod = {}
    for o in cs.ops:
        for y in g.op_by_name(o).outputs:
            prod.setdefault(cs.class_of[y], []).append((o, y))
    readers = {}
    for o in cs.ops:
        for x in dict.fromkeys(g.op_by_name(o).inputs):
            readers.setdefault(x, []).append(o)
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
    leaf = sum(ten[t]["P"][bound] for t in ten if t in cs.params) + len(cs.inputs)
    nodes = op_nodes + collect + supply + shared + leaf
    classes = sum(vclass[t] + sclass[t] for t in ten)
    rows = sum(ops[o][bound] * ops[o]["inputs"] for o in cs.ops) + collect + supply + shared + len(cs.ops) \
        + len(cs.outputs)
    optional = {o for ps in prod.values() if len({p for p, _ in ps}) > 1 for o, _ in ps}
    k = {o: ops[o][bound] + sum(ops[o]["split"][bound][cs.class_of[y]] * ten[cs.class_of[y]]["P"][bound]
                                + ops[o]["chain"][bound][cs.class_of[y]] for y in g.op_by_name(o).outputs) * timed
         for o in cs.ops}
    edges = sum(len(r) for r in readers.values())
    m = str(mesh)
    return dict(
        op_nodes=op_nodes, collect_nodes=collect, supply_nodes_ub=supply, shared_nodes_ub=shared, leaf_nodes=leaf,
        nodes_ub=nodes, classes_ub=classes, ilp_vars_ub=nodes, ilp_rows_ub=rows,
        log10_plans_ub=sum(math.log10(k[o] + (o in optional)) for o in cs.ops) + edges * math.log10(3)
        + sum(math.log10(ten[w]["P"][bound]) for w in cs.params if w in ten),
        log10_sigs_ub=sum(math.log10(ops[o]["sigs"][m] + (o in optional)) for o in cs.ops),
        log10_sigs_edges_ub=sum(math.log10(ops[o]["sigs"][m] + (o in optional)) for o in cs.ops)
        + edges * math.log10(2),
        spmd_op_nodes=sum(ops[o]["spmd"][m] for o in cs.ops),
        n_ops=len(cs.ops), n_tensors=len(ten), n_edges=edges)


def main(size, path):
    nbits = len(atoms(MESHES[0]))
    assert all(len(atoms(m)) == nbits for m in MESHES)       # 3 atoms on every mesh: the op-node space is the same
    res = {}
    for cn in ("C2", "C3", "C4"):
        cs = case(cn, size)
        ops, ten = per_op(cs, nbits), per_tensor(cs, nbits)
        res[cn] = dict(ops=ops, tensors=ten, totals={str(m): {b: totals(cs, ops, ten, m, b) for b in BOUNDS}
                                                     for m in MESHES})
    json.dump(res, open(path, "w"), indent=1, default=str)
    for cn, r in res.items():
        for m, tb in r["totals"].items():
            for b, x in tb.items():
                print(cn, m, b, " ".join(f"{k}={v:.3g}" if isinstance(v, float) else f"{k}={v:.4g}"
                                         for k, v in x.items()))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
