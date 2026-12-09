"""Step 3 D, part 15 (the check-1 failure, diagnosis only): for every violated dagp / dags row of ROWS_JSON (d9_rows.py)
on a T3 program, the program re-solved as d9_rows.py does (test_search.solve), and per row: its nonzero cs terms at the
cu values d9_rows.least_switches gives; per tensor of those cs, every reader option the fixed program selects (x = 1)
with its first-slot share (milp._share), its time digits (axis, n, role, shift), the tensor's route; the u and the
share x min_d CE the row charges; S1's S of the row's ops (d9_rows.s1_times) and, per device, the start of the reader's
first task against the arrival of the first CE copy of that tensor into the device (S1 nodes).
usage: python -P d15_viol.py ROWS_JSON OUT.json  (README section 5 environment)"""
import json
import os
import re
import sys
from collections import defaultdict

from autokernel.price.machine import load
from proto.ir_study.common.cases import case
from proto.ir_study.common.plan import Compute
from proto.ir_study.ir_c import test_search as TS
from proto.ir_study.ir_c.ir import timed
from proto.ir_study.ir_c.milp import US
from proto.ir_study.ir_c.price import CONTRACT


def _module(name):
    import importlib.util
    spec = importlib.util.spec_from_file_location(name, os.path.join(os.path.dirname(__file__), f"{name}.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


R9 = _module("d9_rows")


def main(rows_json, out):
    cs = case("C2", "full")
    m, tab = load("h100x8")
    viol = [v for v in json.load(open(rows_json))["violations"] if v["row"].startswith(("dagp", "dags"))
            and v["program"].startswith("T3 ")]
    by_prog = defaultdict(list)
    for v in viol:
        by_prog[v["program"][3:]].append(v)
    res = []
    for label, prog, choose in TS.PROGRAMS:
        if label not in by_prog:
            continue
        sp, mi, prog, plan, rep = TS.solve(cs, m, tab, prog, choose)
        M = mi.m
        S1, F1 = R9.s1_times(rep, plan)
        sw = R9.least_switches(M)
        cs_t = {}                                   # cs name -> [(cu name, its tensor)]
        for v in M.getVars():
            if v.VarName.startswith("cs["):
                col = M.getCol(v)
                for k in range(col.size()):
                    row = M.getRow(col.getConstr(k))
                    names = [row.getVar(n).VarName for n in range(row.size())]
                    if all(n == v.VarName or n.startswith("cu[") for n in names):
                        cs_t[v.VarName] = [(n, n[3:].rsplit(",", 1)[0]) for n in names if n.startswith("cu[")]
                        break
        readers = defaultdict(list)                 # tensor -> the selected reader options with their share
        for (t, i, j) in sp.pairs:
            users = sp.need[t][j]
            if users[0][0] == CONTRACT:
                continue
            for _, c, r in users:
                if mi.x[c, r].X > 0.5:
                    fam = sp.options[c][r].fam
                    rec = dict(reader=c, option=r, share=mi._share(t, c, r),
                               route=dict(fam.routes).get(t, "stream"),
                               time_digits=[(d.axis, d.n, d.role, list(d.shift)) for _, d in timed(fam.digits)])
                    if rec not in readers[t]:
                        readers[t].append(rec)
        first_ce = defaultdict(lambda: None)        # (tensor, device) -> the finish of its first CE copy into it
        first_task = {}                             # (op, device) -> its first task's start
        for nd in rep.nodes:
            if nd.kind == "ce":
                t = plan.tasks[nd.tasks[0]].tensor
                d = int(re.search(r"->(\d+)$", nd.name).group(1))
                f = first_ce[t, d]
                first_ce[t, d] = nd.finish * US if f is None else min(f, nd.finish * US)
            elif nd.kind == "compute":
                for i in nd.tasks:
                    task = plan.tasks[i]
                    if isinstance(task, Compute):
                        d = next(dev for eng, dev in nd.res if eng == "compute")
                        k = (task.op, d)
                        first_task[k] = min(first_task.get(k, nd.start * US), nd.start * US)
        for v in by_prog[label]:
            c = M.getConstrByName(v["row"])
            row = M.getRow(c)
            terms = []
            for n in range(row.size()):
                x = row.getVar(n)
                if x.VarName.startswith("cs[") and abs(sw.get(x.VarName, 0.0)) > 1e-9:
                    for cu, t in cs_t.get(x.VarName, []):
                        if sw.get(cu, 0.0) > 1e-9:
                            terms.append(dict(cs=x.VarName, cu=cu, tensor=t, u=sw[cu], readers=readers.get(t, []),
                                              first_ce_finish={d: first_ce[t, d] for d in range(mi.world)}))
            ops = re.match(r"^dag[ps]\[(.*)\]$", v["row"]).group(1).split(",")
            rec = dict(program=label, row=v["row"], by=v["by"], S1={o: S1.get(o) for o in ops},
                       first_task={o: {d: first_task.get((o, d)) for d in range(mi.world)} for o in ops}, terms=terms)
            res.append(rec)
            print(f"\n## T3 {label}: {v['row']} violated by {v['by']:.1f} us; S1 S: {rec['S1']}", flush=True)
            for o in ops:
                ft = {d: round(s, 1) for d, s in rec["first_task"][o].items() if s is not None}
                print(f"  S1 first task of {o} per device: {ft}")
            for x in terms:
                print(f"  {x['cs']} <- {x['cu']} = {x['u']:.1f} (tensor {x['tensor']}); first CE copy into each device "
                      f"finishes { {d: round(f, 1) for d, f in x['first_ce_finish'].items() if f is not None} }")
                for r in x["readers"]:
                    print(f"    reader {r['reader']} option {r['option']}: share {r['share']:.4g}, route {r['route']}, "
                          f"time digits {r['time_digits']}")
    json.dump(res, open(out, "w"), indent=1, default=str)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
