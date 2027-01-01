"""Attention table for the full IR C space, step 3: the op_time calls of the attention ops S1 does not price per regional
library call (common/cost.Blocks): the score-part causal alternatives of C5 / C6 (5 inputs; Blocks._causal's
non-regional branch: op_time of the block with both sequence axes whole, x its visible pairs) and the decode attentions
of C7 (not causal: Blocks._leaf, op_time of the block), the attention backwards of C8 (Blocks._leaf: both sequence
axes whole, ir_c/ir.whole_axes).  For every such op, every mesh of cases.MESHES and every digit
tuple of its space (attn_calls.expand: ir_c/space skeletons with local digits and zigzag), the blocks of the family
(ir.instantiate) give the op_time call: the op at the block's extents (sequence axes whole when causal).  A call =
(case, op, extents); its key = price/leaf.leaf_key on Blocks._tiling's graph (the key op_time looks up).
usage: python -P -m proto.ir_study.h100_anchor.nonregional OUT.json PROCESSES [CASE ...] [--sample N]
       (README section 5 environment; C6 shares C5's graph and ops: the C5 calls cover it)"""
from __future__ import annotations

import argparse
import json
import random
import time
from collections import Counter
from multiprocessing import Pool

from proto.ir_study.h100_anchor.attn_calls import expand

_CTX = {}


def nonregional_ops(cs):
    from proto.ir_study.h100_anchor.attn_calls import regional_ops
    g, reg = cs.g, set(regional_ops(cs))
    return [n for n in cs.ops if g.op_by_name(n).kind in ("attention", "attention_bwd") and n not in reg]


def extents_key(g, op, region):
    from proto.ir_study.common.builders import ivs
    ext = {a: sum(hi - lo for lo, hi in ivs(g, region, a)) for a in op.iter_axes}
    if op.spec.get("causal"):
        skip = (op.spec["query_axis"], op.spec["key_axis"])
        ext = {a: (g.axes[a].size if a in skip else n) for a, n in ext.items()}
    return tuple(sorted(ext.items()))


def work(args):
    case_name, mesh, op_name, sks = args
    t0 = time.time()
    from autokernel.mesh.ir import Mesh
    from proto.ir_study.common.cases import case
    from proto.ir_study.ir_c.ir import OpMapping, instantiate
    if case_name not in _CTX:
        _CTX[case_name] = case(case_name, "full")
    g = _CTX[case_name].g
    op = g.op_by_name(op_name)
    m = Mesh(tuple(tuple(d) for d in mesh))
    calls, regions, n = Counter(), set(), 0
    for sk in sks:
        for digits in expand(g, op, mesh, sk):
            n += 1
            for _, per in instantiate(g, m, OpMapping(op_name, digits)):
                for _, reg in per.values():
                    if reg is not None and reg not in regions:
                        regions.add(reg)
                        calls[extents_key(g, op, reg)] += 1
    return case_name, tuple(map(tuple, mesh)), op_name, n, time.time() - t0, dict(calls)


def keys_of(case_name, calls):
    """leaf_key of every (op, extents) call, as Blocks._leaf builds it; and whether leaf_measured.jsonl has it"""
    from autokernel.price.leaf import leaf_key, measured
    from autokernel.price.machine import load
    from proto.ir_study.common.cases import case
    from proto.ir_study.common.cost import Blocks
    cs = case(case_name, "full")
    m, tab = load("h100x8")
    bl = Blocks(cs, m, tab)
    have = measured("h100").t
    out = []
    for op_name, ext in calls:
        op = cs.g.op_by_name(op_name)
        skip = (op.spec["query_axis"], op.spec["key_axis"]) if op.spec.get("causal") else ()
        gm, tiling = bl._tiling(op, dict(ext), skip)
        key = leaf_key(gm, op, tiling)
        out.append((key, key in have))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("procs", type=int)
    ap.add_argument("cases", nargs="*", default=["C5", "C7"])
    ap.add_argument("--sample", type=int, default=0, help="time this many random skeleton chunks per (op, mesh) only")
    args = ap.parse_args()
    from proto.ir_study.common.cases import MESHES, case
    from proto.ir_study.ir_c import space as SP
    t0 = time.time()
    jobs, n_sk, n_chunks = [], Counter(), Counter()
    rng = random.Random(0)
    for name in args.cases:
        cs = case(name, "full")
        for op_name in nonregional_ops(cs):
            op = cs.g.op_by_name(op_name)
            for mesh in MESHES:
                sks = list(SP.skeletons(cs.g, op, mesh))
                n_sk[(name, mesh, op_name)] = len(sks)
                chunks = [(name, mesh, op_name, sks[i:i + 16]) for i in range(0, len(sks), 16)]
                n_chunks[(name, mesh, op_name)] = len(chunks)
                jobs += rng.sample(chunks, min(args.sample, len(chunks))) if args.sample else chunks
    t_enum = time.time() - t0
    calls, n_cores, done_chunks, secs = {}, Counter(), Counter(), Counter()
    with Pool(args.procs) as pool:
        for name, mesh, op_name, n, sec, res in pool.imap_unordered(work, jobs):
            n_cores[(name, mesh, op_name)] += n
            secs[(name, mesh, op_name)] += sec
            done_chunks[(name, mesh, op_name)] += 1
            for ext, cnt in res.items():
                row = calls.setdefault((name, op_name, ext), dict(case=name, op=op_name, ext=[list(x) for x in ext],
                                                                  spaces=[], blocks=0))
                sp = f"{name}|{'x'.join(str(x) for _, x in mesh)}"
                if sp not in row["spaces"]:
                    row["spaces"].append(sp)
                row["blocks"] += cnt
    t_work = time.time() - t0 - t_enum
    rows = sorted(calls.values(), key=lambda r: (r["case"], r["op"], r["ext"]))
    for name in args.cases:
        mine = [r for r in rows if r["case"] == name]
        for r, (key, have) in zip(mine, keys_of(name, [(r["op"], tuple(map(tuple, r["ext"]))) for r in mine])):
            r.update(key=key, in_table=have)
    keys = {r["key"] for r in rows}
    json.dump(dict(cases=args.cases, sample=args.sample,
                   skeletons={f"{a}|{b}|{c}": v for (a, b, c), v in n_sk.items()},
                   chunks={f"{a}|{b}|{c}": v for (a, b, c), v in n_chunks.items()},
                   chunks_done={f"{a}|{b}|{c}": v for (a, b, c), v in done_chunks.items()},
                   cores={f"{a}|{b}|{c}": v for (a, b, c), v in n_cores.items()},
                   chunk_seconds={f"{a}|{b}|{c}": v for (a, b, c), v in secs.items()}, calls=rows,
                   seconds=dict(enumerate=t_enum, work=t_work, total=time.time() - t0)), open(args.out, "w"), indent=1)
    for k in sorted(n_sk):
        print(f"{k[0]} {k[2]} mesh {'x'.join(str(x) for _, x in k[1])}: skeletons {n_sk[k]}, chunks {n_chunks[k]}, "
              f"done {done_chunks[k]}, digit tuples {n_cores[k]}, {secs[k]:.0f} s of work "
              f"(x chunks / done: {secs[k] * n_chunks[k] / max(done_chunks[k], 1):.0f} s)")
    est = sum(secs[k] * n_chunks[k] / max(done_chunks[k], 1) for k in n_sk)
    print(f"work for every chunk, extrapolated per (op, mesh): {est:.0f} process-seconds = {est / args.procs / 60:.1f} min "
          f"on {args.procs} processes")
    for name in args.cases:
        mine = [r for r in rows if r["case"] == name]
        ks = {r["key"] for r in mine}
        print(f"{name}: distinct calls (op, extents) {len(mine)}; distinct leaf keys {len(ks)}; with an exact row in "
              f"leaf_measured.jsonl: {len({r['key'] for r in mine if r['in_table']})}; per op "
              f"{dict(Counter(r['op'] for r in mine))}")
    print(f"all: distinct leaf keys {len(keys)}; skeleton listing {t_enum:.0f} s, blocks {t_work:.0f} s on {args.procs} "
          f"processes ({sum(done_chunks.values())} of {sum(n_chunks.values())} chunks)")


if __name__ == "__main__":
    main()
