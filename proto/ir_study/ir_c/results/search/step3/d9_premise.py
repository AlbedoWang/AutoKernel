"""Step 3 D, part 9 (premise check, nothing changed): may the lowering run two adjacent ops of the compute stream that
share no data edge out of their stream order?  The MILP's stream row (milp.py _stream) puts b after a (S_b >= F_a) when
b reads nothing a writes.  For every program below, lowered and priced by S1 (C2 full, flat 8, h100x8 model values),
every adjacent pair (a, b) of the ops the plan computes, in case.ops order, with no class a writes among b's inputs,
per device, on S1's compute stream of that device (its launches in S1's order):
  interleave  a launch of b that holds no task of a runs before a launch of a that holds no task of b (b starts before
              a's last launch ends);
  reorder     b's first launch runs before a's first launch;
  shared      a launch holds tasks of both (a fused group: one kernel), reported apart.
multi[o]: the op has more than one compute task on some device (a time loop: slots > 1).  Counts per (multi[a],
multi[b]) with examples (program, pair, devices, launch times).
Programs: the 32 of T3 (test_search.PROGRAMS; the four fused ones as T3 fuses them: test_search.solve), the 25 expert
starts as D6 priced them (fused, b_baseline's best 1/N placement), the 9 programs of the D6 pools (o among them).
usage: python -P d9_premise.py OUT.json D6_BASELINE_JSON D6_STARTS_JSON D6_NOSTART_JSON
       (README section 5 environment)"""
import json
import sys
from collections import Counter, defaultdict
from dataclasses import replace

from autokernel.price.machine import load
from proto.ir_study.common.cases import MESHES, case
from proto.ir_study.common.cost import Blocks, price
from proto.ir_study.common.plan import Compute
from proto.ir_study.h100_anchor.plans import program_from_json
from proto.ir_study.ir_c import experts as E
from proto.ir_study.ir_c import test_search as TS
from proto.ir_study.ir_c.ir import Digit
from proto.ir_study.ir_c.lower import lower
from proto.ir_study.ir_c.milp import fuse

MESH = MESHES[0]


def check(cs, name, plan, rep):
    g = cs.g
    writer = {cs.class_of.get(o, o): op for op in cs.ops for o in g.op_by_name(op).outputs}
    ops_of = defaultdict(set)                       # node -> ops it computes
    tasks = defaultdict(Counter)                    # op -> device -> compute tasks
    for t in plan.tasks:
        if isinstance(t, Compute):
            tasks[t.op][t.dev] += 1
    stream = defaultdict(list)                      # device -> compute launches in S1's order
    for k, nd in enumerate(rep.nodes):
        if nd.kind != "compute":
            continue
        for i in nd.tasks:
            if isinstance(plan.tasks[i], Compute):
                ops_of[k].add(plan.tasks[i].op)
        stream[nd.res[0][1]].append(k)
    for d in stream:
        stream[d].sort(key=lambda k: rep.nodes[k].order)
    present = [op for op in cs.ops if op in tasks]
    multi = {op: max(tasks[op].values()) > 1 for op in present}
    out = []
    for a, b in zip(present, present[1:]):
        if any(writer.get(cs.class_of.get(t, t)) == a for t in g.op_by_name(b).inputs):
            continue
        rec = dict(program=name, a=a, b=b, multi_a=multi[a], multi_b=multi[b], interleave=[], reorder=[], shared=[])
        for d, ks in stream.items():
            pos = {k: n for n, k in enumerate(ks)}
            A = [k for k in ks if a in ops_of[k]]
            B = [k for k in ks if b in ops_of[k]]
            if not A or not B:
                continue
            both = set(A) & set(B)
            if both:
                rec["shared"].append(d)
            a_only, b_only = [k for k in A if k not in both], [k for k in B if k not in both]
            if a_only and b_only and min(pos[k] for k in b_only) < max(pos[k] for k in a_only):
                kb = min(b_only, key=lambda k: pos[k])
                ka = max(a_only, key=lambda k: pos[k])
                rec["interleave"].append((d, rep.nodes[kb].start * 1e6, rep.nodes[ka].finish * 1e6))
            if min(pos[k] for k in B) < min(pos[k] for k in A):
                kb, ka = min(B, key=lambda k: pos[k]), min(A, key=lambda k: pos[k])
                rec["reorder"].append((d, rep.nodes[kb].start * 1e6, rep.nodes[ka].start * 1e6))
        out.append(rec)
    return out


def main(out, baseline, starts, nostart):
    cs = case("C2", "full")
    m, tab = load("h100x8")
    blocks = Blocks(cs, m, tab)
    jobs = []
    for label, prog, choose in TS.PROGRAMS:
        if choose:
            _, _, prog, plan, rep = TS.solve(cs, m, tab, prog, choose)
        else:
            plan = lower(cs, MESH, prog)
            rep = price(cs, plan, m, tab, blocks)
        jobs.append((f"T3 {label}", plan, rep))
    best = {(p["program"], json.dumps(p["knobs"], sort_keys=True)): p for p in json.load(open(baseline))["programs"]}
    for label, knobs, make in E.programs(cs, MESH):
        ref = best.get((label, json.dumps(knobs, sort_keys=True)))
        if not ref or "best" not in ref:
            continue
        params = tuple((w, tuple(Digit(a, n, u) for (u, n), a in zip(MESH, axes))) for w, axes in ref["best"]["params"])
        prog, _ = fuse(cs, MESH, make(), m, tab, blocks)
        plan = lower(cs, MESH, replace(prog, params=params))
        jobs.append((f"expert {label} {knobs}", plan, price(cs, plan, m, tab, blocks)))
    seen = set()
    for path, run in ((starts, "starts"), (nostart, "nostart")):
        for k, row in enumerate(json.load(open(path))["rows_"]):
            if row.get("s1") is None or row["signature"] in seen:
                continue
            seen.add(row["signature"])
            plan = lower(cs, MESH, program_from_json(row["program"]))
            jobs.append((f"pool {run} {k + 1} {row['signature']}", plan, price(cs, plan, m, tab, blocks)))
    recs = [r for name, plan, rep in jobs for r in check(cs, name, plan, rep)]
    table = defaultdict(lambda: Counter())
    for r in recs:
        key = (int(r["multi_a"]), int(r["multi_b"]))
        table[key]["pairs"] += 1
        table[key]["interleave"] += bool(r["interleave"])
        table[key]["reorder"] += bool(r["reorder"])
        table[key]["shared"] += bool(r["shared"])
    json.dump(dict(programs=[name for name, _, _ in jobs], pairs=recs,
                   table={f"{k[0]},{k[1]}": dict(v) for k, v in table.items()}), open(out, "w"), indent=1, default=str)
    print(f"{len(jobs)} programs, {len(recs)} adjacent pairs without a data edge\n")
    print("| multi[a], multi[b] | pairs | interleave (some device) | reorder (some device) | one fused launch |\n"
          "|---|---|---|---|---|")
    for k in sorted(table):
        v = table[k]
        print(f"| {k[0]}, {k[1]} | {v['pairs']} | {v['interleave']} | {v['reorder']} | {v['shared']} |")
    for kind in ("interleave", "reorder"):
        for k in sorted(table):
            ex = [r for r in recs if (int(r["multi_a"]), int(r["multi_b"])) == k and r[kind]]
            if not ex:
                continue
            print(f"\n{kind}, multi = {k}: {len(ex)} pairs; examples (program: a -> b, devices, first b start / "
                  f"{'last a end' if kind == 'interleave' else 'first a start'} us):")
            seen_pairs = set()
            for r in ex:
                if (r["a"], r["b"]) in seen_pairs and len(seen_pairs) > 6:
                    continue
                seen_pairs.add((r["a"], r["b"]))
                d, t1, t2 = r[kind][0]
                print(f"  {r['program']}: {r['a']} -> {r['b']}, devices {[x[0] for x in r[kind]]}, device {d}: "
                      f"{t1:.1f} / {t2:.1f}")
                if len(seen_pairs) > 12:
                    break


if __name__ == "__main__":
    main(*sys.argv[1:5])
