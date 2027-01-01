"""H100 calibration step 1(a): the distinct attention library calls S1 prices in the IR C spaces of the full layers C4
and C6 on the meshes 8 and 2x4 (CASES, MESH_NAMES_ENUM; CLAUDE.md Hard Scope Gate, 2026-12-10 -- the earlier runs
enumerated C2 and C5 on cases.MESHES, h100_calib/attention/attn_calls.log).

For every regional attention op of the case (common/cost._regional: three bf16 operands, dispatched to cuDNN or flash),
every mesh of MESH_NAMES_ENUM and every digit tuple of its space (ir_c/space.cores: skeletons with local digits and
zigzag), the family's blocks (ir.instantiate, every slot and device) are cut into the pieces S1 prices one library call
each (runtime/dispatch._attention_interval_pieces over the block's query / key intervals, as cost.Blocks._causal): a
call is (batch, query heads, KV heads, D_qk, D_v, rows, keys, diagonal or full).  Whether the block writes a partial
with its LSE or values does not change the call (runtime/lib._sdpa_cudnn computes the LSE either way); both uses are
counted.
Mode `plans`: the calls of the attention tasks of the given plans (plans.py JSON) only, in the same format.
usage: python -P -m proto.ir_study.h100_anchor.attn_calls OUT.json [PROCESSES]   (README section 5 environment)
       python -P -m proto.ir_study.h100_anchor.attn_calls plans OUT.json PLAN.json ..."""
from __future__ import annotations

import json
import math
import sys
import time
from collections import Counter
from multiprocessing import Pool

CASES = ("C4", "C6")
MESH_NAMES_ENUM = ("8", "2x4")


def regional_ops(cs):
    from proto.ir_study.common.cost import _regional
    from autokernel.runtime.dispatch import library_op
    g = cs.g
    return [n for n in cs.ops if g.op_by_name(n).kind == "attention" and g.op_by_name(n).spec.get("causal")
            and _regional(g, library_op(g, g.op_by_name(n)))]


def call_of(g, op, region, flash):
    """the library calls of one block: [((B, Hq, Hkv, Dqk, Dv, rows, keys, diagonal), the block's extents of the op's
    other (head / batch / inner) axes, complete)]"""
    from autokernel.runtime.dispatch import _attention_interval_pieces, attention_roles
    from proto.ir_study.common.builders import coverage, cov_boxes, covers, ivs, needed, project
    ext = {a: sum(hi - lo for lo, hi in ivs(g, region, a)) for a in op.iter_axes}
    size = lambda axes: math.prod(ext.get(a, g.axes[a].size) for a in axes)          # noqa: E731
    q, k, v = op.inputs[:3]
    _, bq, hq, _, iq = attention_roles(g, op, q)
    _, _, hk, _, _ = attention_roles(g, op, k)
    _, _, _, _, iv = attention_roles(g, op, v)
    rows, cols = ivs(g, region, op.spec["query_axis"]), ivs(g, region, op.spec["key_axis"])
    complete = all(cov is None or covers(g, cov_boxes(cov), needed(g, op, o, project(g, op, region, o)))
                   for o in op.outputs for cov in [coverage(g, op, o, region)])
    head = (size(bq), size(hq), size(hk), size(iq), size(iv))
    other = tuple(sorted((a, n) for a, n in ext.items() if a not in (op.spec["query_axis"], op.spec["key_axis"])))
    return [(head + (n, kk, bool(d)), other, complete)
            for _, n, _, kk, d in _attention_interval_pieces(rows, cols, True, prefix=flash)]


def expand(g, op, mesh, sk):
    """the digit tuples of one skeleton with local digits and zigzag, each checked by ir.check_family (the body of
    space.cores for one skeleton, split out so that skeletons run in parallel)"""
    import itertools
    from autokernel.mesh.ir import Illegal
    from proto.ir_study.ir_c.ir import LOCAL, AxisSplit, OpMapping, check_family
    from proto.ir_study.ir_c.space import LOCALS
    dims = dict(mesh)
    axes = list(dict.fromkeys(d.axis for d in sk))
    per_axis = [[(e, z) for e in (None, *LOCALS) for z in ((False, True) if g.axes[a].has("causal") else (False,))]
                for a in axes]
    for choice in itertools.product(*per_axis):
        loc = tuple(AxisSplit(a, e, LOCAL) for a, (e, _) in zip(axes, choice) if e)
        digits = loc + tuple(AxisSplit(d.axis, d.n, d.role, tuple(j + len(loc) for j in d.shift)) for d in sk)
        zig = {a for a, (_, z) in zip(axes, choice) if z}
        first = {}
        for i, d in enumerate(digits):
            first.setdefault(d.axis, i)
        digits = tuple(AxisSplit(d.axis, d.n, d.role, d.shift, zigzag=d.axis in zig and first[d.axis] == i)
                       for i, d in enumerate(digits))
        try:
            check_family(g, dims, OpMapping(op.name, digits))
        except Illegal:
            continue
        yield digits


_CTX = {}


def work(args):
    case_name, mesh, op_name, sks = args
    from autokernel.mesh.ir import Mesh
    from autokernel.runtime.dispatch import dispatch
    from proto.ir_study.common.cases import case
    from proto.ir_study.ir_c.ir import OpMapping, instantiate
    if case_name not in _CTX:
        _CTX[case_name] = case(case_name, "full")
    cs = _CTX[case_name]
    g = cs.g
    op = g.op_by_name(op_name)
    flash = dispatch(g, op) == "flash"
    m = Mesh(tuple(tuple(d) for d in mesh))
    calls, regions, n = Counter(), set(), 0
    for sk in sks:
        for digits in expand(g, op, mesh, sk):
            n += 1
            for _, per in instantiate(g, m, OpMapping(op_name, digits)):
                for _, reg in per.values():
                    if reg is not None and reg not in regions:
                        regions.add(reg)
                        for c, other, complete in call_of(g, op, reg, flash):
                            calls[(c, other, complete)] += 1
    return case_name, tuple(map(tuple, mesh)), op_name, n, dict(calls)


def main(out, procs=32):
    from proto.ir_study.common.cases import MESH_NAMES, case
    from proto.ir_study.ir_c import space as SP
    t0 = time.time()
    jobs, n_sk = [], Counter()
    for name in CASES:
        cs = case(name, "full")
        for op_name in regional_ops(cs):
            op = cs.g.op_by_name(op_name)
            for mesh in (MESH_NAMES[n] for n in MESH_NAMES_ENUM):
                sks = list(SP.skeletons(cs.g, op, mesh))
                n_sk[(name, mesh, op_name)] = len(sks)
                for i in range(0, len(sks), 16):
                    jobs.append((name, mesh, op_name, sks[i:i + 16]))
    t_enum = time.time() - t0
    calls, n_cores = {}, Counter()
    with Pool(procs) as pool:
        for name, mesh, op_name, n, res in pool.imap_unordered(work, jobs):
            n_cores[(name, mesh, op_name)] += n
            for (c, other, complete), k in res.items():
                key = (name, op_name, other, c[5], c[6], c[7])
                row = calls.setdefault(key, dict(case=name, op=op_name, other=[list(x) for x in other], B=c[0],
                                                  Hq=c[1], Hkv=c[2], Dqk=c[3], Dv=c[4], rows=c[5], keys=c[6],
                                                  diagonal=c[7], spaces=[], complete=False, partial=False))
                sp = f"{name}|{'x'.join(str(x) for _, x in mesh)}"
                if sp not in row["spaces"]:
                    row["spaces"].append(sp)
                row["complete" if complete else "partial"] = True
    rows = sorted(calls.values(), key=lambda r: (r["case"], r["Hq"], r["rows"], r["keys"], r["diagonal"]))
    json.dump(dict(skeletons={f"{a}|{b}|{c}": n for (a, b, c), n in n_sk.items()},
                   cores={f"{a}|{b}|{c}": n for (a, b, c), n in n_cores.items()}, calls=rows,
                   seconds=dict(enumerate=t_enum, total=time.time() - t0)), open(out, "w"), indent=1)
    print(f"skeletons per (case, mesh, op): {dict(n_sk)}")
    print(f"digit tuples (cores) per (case, mesh, op): {dict(n_cores)}")
    print(f"distinct library calls: {len(rows)}; by case: {dict(Counter(r['case'] for r in rows))}; "
          f"diagonal {sum(r['diagonal'] for r in rows)}, full {sum(not r['diagonal'] for r in rows)}; "
          f"{time.time() - t0:.0f} s")


def plan_calls(out, paths):
    from autokernel.runtime.dispatch import dispatch
    from proto.ir_study.common.cases import case
    from proto.ir_study.h100_anchor.plans import load
    calls = {}
    for path in paths:
        plan, _, rec = load(path)
        cs = case(plan.case, "full")
        g = cs.g
        regional = set(regional_ops(cs))
        for t in plan.tasks:
            if getattr(t, "op", None) not in regional:
                continue
            op = g.op_by_name(t.op)
            for c, other, complete in call_of(g, op, t.region, dispatch(g, op) == "flash"):
                key = (plan.case, t.op, other, c[5], c[6], c[7])
                row = calls.setdefault(key, dict(case=plan.case, op=t.op, other=[list(x) for x in other], B=c[0],
                                                  Hq=c[1], Hkv=c[2], Dqk=c[3], Dv=c[4], rows=c[5], keys=c[6],
                                                  diagonal=c[7], spaces=[], complete=False, partial=False))
                if rec["label"] not in row["spaces"]:
                    row["spaces"].append(rec["label"])
                row["complete" if complete else "partial"] = True
    rows = sorted(calls.values(), key=lambda r: (r["case"], r["Hq"], r["rows"], r["keys"], r["diagonal"]))
    json.dump(dict(plans=list(paths), calls=rows), open(out, "w"), indent=1)
    print(f"distinct library calls of {len(paths)} plans: {len(rows)}")


if __name__ == "__main__":
    if sys.argv[1] == "plans":
        plan_calls(sys.argv[2], sys.argv[3:])
    else:
        main(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 32)
