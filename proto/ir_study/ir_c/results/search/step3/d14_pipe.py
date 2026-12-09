"""Step 3 D, part 14 (rule 6 of the user's add-on): for every edge the fixed o solve pipelines (pipe = 1), the MILP's
per-slot rows against S1's per-slot transfers, and the rows that could charge the edge's transfer.  The program o
(RUN_JSON rows_, signature 0f4a85e7cd) fixed in FMILP(PICKLE) as d14_diag.py fixes it (d7_diag.fix_program; T, MIPGap
0; then binaries fixed and sum(S + F) minimized).  Per pipelined edge (t, p, c, entry = (axis, n, shifted)):
  MILP (factored.FMILP._edge_rows): n; last and tail (the edge's selected pairs' lags, us); task(p, 0), task(c, -1);
    the pipe rows S_c >= S_p + task(p, 0) + last / n and F_c >= F_p + merge + tail / n + task(c, -1) with both sides'
    values; block[t, c] (relaxed by M x credit) with its slack; whether c's option is whole-first for t
    (milp._whole_first: one task per device -- else t's CE is in no cu, so in no dagp / dags row); dagi[p, c, d] and
    the copy / copy_src engine rows (T >= the sum) at every reader / source device;
  S1 (timeline_o.csv of d14_diag.py): the CE nodes of tensor t per receiver and plan step (slot): count, summed
    duration, first ready, first start, last finish; the consumer's launches on that receiver with their starts.
usage: python -P d14_pipe.py PICKLE RUN_JSON TIMELINE_CSV OUT.json  (README section 5 environment)"""
import csv
import json
import os
import re
import sys
from collections import defaultdict

import gurobipy as gp
from gurobipy import GRB

from autokernel.price.machine import load
from proto.ir_study.common.cases import case
from proto.ir_study.ir_c.factored import FMILP, FSpace


def _module(name):
    import importlib.util
    spec = importlib.util.spec_from_file_location(name, os.path.join(os.path.dirname(__file__), f"{name}.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


D7 = _module("d7_diag")
SIG = "0f4a85e7cd"


def val(e):
    return e if isinstance(e, (int, float)) else (e.X if hasattr(e, "X") else e.getValue())


def main(path, run, timeline, out):
    cs = case("C5", "full")
    m, tab = load("h100x8")
    row = next(r for r in json.load(open(run))["rows_"] if r["signature"] == SIG)
    fs = FSpace.load(path, cs, m, tab)
    mi = FMILP(fs, threads=8)
    mi.m.update()
    M = mi.m
    M.Params.OutputFlag = 0
    M.Params.MIPGap = 0.0
    prog = D7.D5.program(row["program"])
    pick, notes, fixed = D7.fix_program(mi, fs, prog, cs, {})
    M.optimize()
    T = mi.T.X
    for v in M.getVars():
        if v.VType == GRB.BINARY:
            v.LB = v.UB = round(v.X)
    mi.T.UB = T + 1e-6
    M.setObjective(gp.quicksum(mi.Sv.values()) + gp.quicksum(mi.Fv.values()), GRB.MINIMIZE)
    M.optimize()
    cons = M.getConstrs()
    names = {n: c for c, n in zip(cons, M.getAttr("ConstrName", cons)) if n.startswith(("block[", "dagi[", "engine["))}
    nodes = list(csv.DictReader(open(timeline)))
    res = dict(T=T, edges=[])
    for (t, p, c, entry), v in mi.pipe.items():
        if v.X < 0.5:
            continue
        n = entry[1]
        credit, last, _, tail, big = mi.edges[t, p, c]
        merge = mi.merge_tail(fs, t, p)
        tp0, tc1 = val(mi.task(p, 0)), val(mi.task(c, -1))
        L, Tl, mg = val(last), val(tail), val(merge)
        S, F = {o: mi.Sv[o].X for o in (p, c)}, {o: mi.Fv[o].X for o in (p, c)}
        pipe_s = dict(lhs=S[c], rhs=S[p] + tp0 + L / n, room=S[c] - (S[p] + tp0 + L / n))
        pipe_f = dict(lhs=F[c], rhs=F[p] + mg + Tl / n + tc1, room=F[c] - (F[p] + mg + Tl / n + tc1))
        blk = names.get(f"block[{t},{c}]")
        r = pick[c]
        whole = mi._whole_first(t, c, r)
        pairs, _ = D7.edge_pairs(mi, fs, t, p, c, 0)
        readers = sorted({int(re.search(r"->(\d+)$", x["name"]).group(1)) for x in nodes
                          if x["kind"] == "ce" and x["tensor"] == t})
        sources = sorted({int(re.search(r" (\d+)->", x["name"]).group(1)) for x in nodes
                          if x["kind"] == "ce" and x["tensor"] == t})
        rows = {}
        for d in range(mi.world):
            for nm in (f"dagi[{p},{c},{d}]", f"engine[copy,{d}]", f"engine[copy_src,{d}]"):
                if nm in names and (d in readers or (nm.startswith("engine[copy_src") and d in sources)
                                    or nm.startswith("dagi")):
                    rows[nm] = dict(room=-names[nm].Slack)
        s1 = defaultdict(lambda: dict(count=0, dur=0.0, ready=None, start=None, finish=None))
        for x in nodes:
            if x["kind"] != "ce" or x["tensor"] != t:
                continue
            dst = int(re.search(r"->(\d+)$", x["name"]).group(1))
            step = json.loads(x["order"])[0]
            g = s1[f"{dst}|{step}"]
            g["count"] += 1
            g["dur"] += float(x["dur"])
            g["ready"] = float(x["ready"]) if g["ready"] is None else min(g["ready"], float(x["ready"]))
            g["start"] = float(x["start"]) if g["start"] is None else min(g["start"], float(x["start"]))
            g["finish"] = float(x["finish"]) if g["finish"] is None else max(g["finish"], float(x["finish"]))
        launches = defaultdict(list)
        for x in nodes:
            if x["kind"] == "compute" and c in json.loads(x["ops"]):
                launches[json.loads(x["res"])[0]].append((float(x["start"]), float(x["finish"])))
        e = dict(edge=[t, p, c], entry=[str(x) for x in entry], n=n, last=L, tail=Tl, merge=mg, task_p0=tp0,
                 task_c_last=tc1, pipe_start_row=pipe_s, pipe_finish_row=pipe_f,
                 block_room=-blk.Slack if blk is not None else None, whole_first=whole, option=r,
                 c_time=[list(map(str, x)) for x in fs.options[c][r].time], pairs=pairs, readers=readers,
                 sources=sources, rows=rows, s1_slots=dict(s1), s1_consumer_launches=dict(launches),
                 milp_S=S, milp_F=F)
        res["edges"].append(e)
        print(f"\n## edge {t}: {p} -> {c}, entry {entry} (n = {n}); whole-first for {c}: {whole}")
        print(f"  MILP: last {L:.1f}, tail {Tl:.1f}, merge {mg:.1f}, task(p,0) {tp0:.1f}, task(c,-1) {tc1:.1f}; "
              f"per-slot lag last/n {L / n:.1f}, tail/n {Tl / n:.1f}")
        print(f"  pipe start row: S_c {pipe_s['lhs']:.1f} >= S_p + task(p,0) + last/n = {pipe_s['rhs']:.1f} (room "
              f"{pipe_s['room']:.1f}); pipe finish row: F_c {pipe_f['lhs']:.1f} >= {pipe_f['rhs']:.1f} (room "
              f"{pipe_f['room']:.1f}); block row room {e['block_room']}")
        for x in pairs:
            print(f"  pair: block {x['block']:.1f}, per reader {x['per_reader_min']:.1f}-{x['per_reader_max']:.1f}, "
                  f"tail {x['tail']:.1f}, step {x['step']}, CE busy per device {x['busy']}")
        print(f"  rows (room = rhs side - lhs side, us): " + ", ".join(f"{k} {v['room']:.1f}" for k, v in rows.items()))
        print(f"  S1 per receiver|step: " + "; ".join(
            f"{k}: {g['count']} copies, {g['dur']:.1f} us, ready {g['ready']:.1f}, start {g['start']:.1f}, finish "
            f"{g['finish']:.1f}" for k, g in sorted(s1.items())))
        print(f"  S1 {c} launches per device: " + "; ".join(
            f"{k}: " + ", ".join(f"{a:.1f}-{b:.1f}" for a, b in sorted(v)) for k, v in sorted(launches.items())))
    json.dump(res, open(out, "w"), indent=1, default=str)


if __name__ == "__main__":
    main(*sys.argv[1:5])
