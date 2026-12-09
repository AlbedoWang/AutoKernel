"""Attention table for the full IR C space, step 2: with the staged rows in the table, does S1 still price any regional
attention piece by the roofline?  Run in a temporary copy of the source whose tables/h100/leaf_measured.jsonl has
space_rows.jsonl appended (the real table and common/cost.py untouched).
  calls     every call of attn_calls.json through cost.Blocks._call (its lookup, piece_key on Blocks._tiling's graph):
            Blocks.fallback counts the calls without a row (must be 0)
  blocks    end to end on a sample: every block of the digit tuples of SAMPLE random skeleton chunks per (case, mesh)
            priced by Blocks.compute (the path S1 takes), Blocks.fallback summed
  eff       price/leaf.noncausal_attention_eff with the real table (REAL_TABLE: a copy of the worktree's) and with the
            copy's (real + staged rows)
  existing  the table's calib_micro rows (8.3) that the batch measured again: new / old
usage: PYTHONPATH=<copy> python -P <copy>/proto/ir_study/ir_c/results/search/h100_calib/attention/fallback_space.py
       ATTN_CALLS.json SPACE_ROWS.jsonl REAL_TABLE SAMPLE PROCESSES"""
from __future__ import annotations

import json
import random
import statistics
import sys
import time
from collections import Counter
from multiprocessing import Pool

_CTX = {}


def _blocks(name):
    from autokernel.price.machine import load
    from proto.ir_study.common.cases import case
    from proto.ir_study.common.cost import Blocks
    if name not in _CTX:
        m, tab = load("h100x8")
        _CTX[name] = Blocks(case(name, "full"), m, tab)
    return _CTX[name]


def calls_check(calls):
    from autokernel.runtime.dispatch import dispatch, library_op
    n = 0
    for c in calls:
        bl = _blocks(c["case"])
        g = bl.g
        op = g.op_by_name(c["op"])
        qa, ka = op.spec["query_axis"], op.spec["key_axis"]
        ext = {**{a: v for a, v in c["other"]}, qa: g.axes[qa].size, ka: g.axes[ka].size}
        gm, tiling = bl._tiling(op, ext, (qa, ka))
        heads = tuple(sorted((a, v) for a, v in ext.items() if a not in (qa, ka)))
        bl._call(gm, op, library_op(g, op), tiling, dispatch(g, op) == "flash",
                 (0, c["rows"], 0, c["keys"], c["diagonal"]), heads)
        n += 1
    return n, sum(sum(b.fallback.values()) for b in _CTX.values())


def blocks_job(args):
    case_name, mesh, op_name, sks = args
    from autokernel.mesh.ir import Mesh
    from proto.ir_study.h100_anchor.attn_calls import expand
    from proto.ir_study.ir_c.ir import Family, instantiate
    bl = _blocks(case_name)
    g = bl.g
    op = g.op_by_name(op_name)
    m = Mesh(tuple(tuple(d) for d in mesh))
    before = sum(bl.fallback.values())
    n = 0
    for sk in sks:
        for digits in expand(g, op, mesh, sk):
            for _, per in instantiate(g, m, Family(op_name, digits)):
                for _, reg in per.values():
                    if reg is not None:
                        bl.compute(op_name, reg)
                        n += 1
    return case_name, n, sum(bl.fallback.values()) - before, dict(bl.fallback)


def main(calls_path, rows_path, real_table, sample, procs):
    from autokernel import paths
    from autokernel.price import leaf
    from autokernel.price.machine import load
    from proto.ir_study.common.cases import MESHES, case
    from proto.ir_study.h100_anchor.attn_calls import CASES, regional_ops
    from proto.ir_study.ir_c import space as SP
    t0 = time.time()
    calls = json.load(open(calls_path))["calls"]
    staged = {json.loads(ln)["key"]: json.loads(ln)["us"] for ln in open(rows_path) if ln.startswith("{")}
    table = paths.table("h100", "leaf_measured")
    rows = [json.loads(ln) for ln in open(table) if ln.startswith("{")]
    print(f"table {table}: {len(rows)} rows, of them staged rows {sum(r['key'] in staged for r in rows)} "
          f"(space_rows.jsonl: {len(staged)})")
    # existing calib_micro rows measured again (the first occurrence in the table is the earlier one)
    first = {}
    for r in rows:
        first.setdefault(r["key"], r)
    old = [r for r in first.values() if "calib_micro.py attention (results" in r.get("source", "")]
    again = [(r["key"], staged[r["key"]] / r["us"]) for r in old if r["key"] in staged]
    rs = [x for _, x in again]
    print(f"existing calib_micro attention rows: {len(old)}; measured again by the batch: {len(again)}; new / old: "
          + (f"median {statistics.median(rs):.4f}, min {min(rs):.4f}, max {max(rs):.4f}" if rs else "-"))
    # noncausal_attention_eff: the real table (REAL_TABLE) and the copy's table (real + staged rows)
    m, _ = load("h100x8")
    tc, hbm, sms = m.gpu.compute["tc"], m.memories["hbm"].peak, m.gpu.sms
    with_all = leaf.noncausal_attention_eff("h100", tc, hbm, sms)
    copy_table = leaf._MEAS.pop("h100")
    leaf._MEAS["h100"] = leaf.MeasuredLeaves(real_table)
    leaf._NC_EFF.clear()
    real = leaf.noncausal_attention_eff("h100", tc, hbm, sms)
    leaf._MEAS["h100"] = copy_table
    leaf._NC_EFF.clear()
    print(f"noncausal_attention_eff h100: real table {real:.4f}; with the staged rows {with_all:.4f}")
    # every call through Blocks._call
    t1 = time.time()
    n, fb = calls_check(calls)
    print(f"calls: {n} through Blocks._call; Blocks.fallback {fb} ({time.time() - t1:.0f} s)")
    # end to end on sampled skeleton chunks
    rng = random.Random(0)
    jobs = []
    for name in CASES:
        cs = case(name, "full")
        for op_name in regional_ops(cs):
            op = cs.g.op_by_name(op_name)
            for mesh in MESHES:
                sks = list(SP.skeletons(cs.g, op, mesh))
                chunks = [(name, mesh, op_name, sks[i:i + 16]) for i in range(0, len(sks), 16)]
                jobs += rng.sample(chunks, min(sample, len(chunks)))
    _CTX.clear()
    tot, fbs, missing = Counter(), Counter(), Counter()
    with Pool(procs) as pool:
        for name, k, f, fbd in pool.imap_unordered(blocks_job, jobs):
            tot[name] += k
            fbs[name] += f
            missing.update({(name,) + tuple(map(str, key)): v for key, v in fbd.items()})
    print(f"blocks: {len(jobs)} sampled skeleton chunks, blocks priced by Blocks.compute {dict(tot)}; Blocks.fallback "
          f"{dict(fbs)}" + (f"; pieces without a row (cumulative per worker): {list(missing.items())[:10]}" if missing
                             else ""))
    print(f"({time.time() - t0:.0f} s)")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]), int(sys.argv[5]))
