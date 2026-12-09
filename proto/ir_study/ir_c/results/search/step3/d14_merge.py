"""Step 3 D, part 14 (item 6): the C5 re-rank of the D13 measurement run merged with every mapped start, from the saved
JSONs, nothing solved: the run's rows_ (RUN_JSON: the pool's top programs with their MILP T) lowered again, every
mapped start of BUILD_JSON (d2_build.py: its fixed-solve MILP T and x, f, mat, z) added by d4_solve.merge_starts (the
code d4_solve.py now runs: milp.assemble, deduped by signature), each priced by S1 and the whole re-ranked by S1.
usage: python -P d14_merge.py RUN_JSON BUILD_JSON PICKLE OUT.json  (README section 5 environment)"""
import hashlib
import json
import os
import sys

from autokernel.price.machine import load
from proto.ir_study.common.cases import MESHES, case
from proto.ir_study.common.cost import price
from proto.ir_study.common.signature import signature
from proto.ir_study.ir_c.factored import FSpace
from proto.ir_study.ir_c.lower import lower


def _module(name):
    import importlib.util
    spec = importlib.util.spec_from_file_location(name, os.path.join(os.path.dirname(__file__), f"{name}.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


D4 = _module("d4_solve")
D5 = _module("d5_diag")
MESH = MESHES[0]


def main(run, build, path, out):
    cs = case("C5", "full")
    m, tab = load("h100x8")
    fs = FSpace.load(path, cs, m, tab)
    best = {}
    for r in json.load(open(run))["rows_"]:
        prog = D5.program(r["program"])
        plan = lower(cs, MESH, prog)
        sig = signature(cs, plan)
        if sig not in best or r["milp"] < best[sig]["T"]:
            best[sig] = dict(T=r["milp"], k=r["pool_index"], prog=prog, plan=plan, starts=[])
    pool = len(best)
    D4.merge_starts(cs, fs, build, best)
    rows = []
    for sig, b in best.items():
        rep = price(cs, b["plan"], m, tab, fs.blocks)
        rows.append(dict(signature=hashlib.sha1(repr(sig.key).encode()).hexdigest()[:10], milp=b["T"],
                         s1=rep.makespan, pool_index=b["k"], starts=b["starts"],
                         breakdown={k: v for k, v in rep.breakdown.items()}))
    rows.sort(key=lambda r: r["s1"])
    resolved = {r["program"]: r.get("s1_resolved") for r in json.load(open(build))["rows"]}
    check = [(n, abs(r["s1"] - resolved[n]) * 1e6) for r in rows for n in r["starts"] if resolved.get(n) is not None
             and r["milp"] == next(x.get("milp") for x in json.load(open(build))["rows"] if x["program"] == n)]
    json.dump(dict(run=run, build=build, pool_signatures=pool, rows=rows,
                   roofline_pieces=sum(fs.blocks.fallback.values())), open(out, "w"), indent=1, default=str)
    print(f"{pool} pool signatures + the starts of {build} -> {len(rows)} signatures\n")
    print("| S1 rank | MILP ms | S1 ms | MILP / S1 | signature | from | compute | CE | wait comm | launches |\n"
          "|---|---|---|---|---|---|---|---|---|---|")
    for k, r in enumerate(rows, 1):
        b = r["breakdown"]
        src = ("pool " + str(r["pool_index"]) if r["pool_index"] is not None else "") + \
            (("; " if r["pool_index"] is not None else "") + "start: " + ", ".join(r["starts"]) if r["starts"] else "")
        print(f"| {k} | {r['milp'] * 1e3:.3f} | {r['s1'] * 1e3:.3f} | {r['milp'] / r['s1']:.3f} | {r['signature']} | "
              f"{src} | {b['compute'] * 1e3:.3f} | {b['ce'] * 1e3:.3f} | {b['wait_comm'] * 1e3:.3f} | "
              f"{b['kernels']} |")
    print(f"\nassemble check: {len(check)} starts whose row keeps their own MILP T; largest |S1 here - d2_build's S1 "
          f"resolved| {max((d for _, d in check), default=0.0):.3e} us")
    print(f"attention pieces priced by the roofline: {sum(fs.blocks.fallback.values())}")


if __name__ == "__main__":
    main(*sys.argv[1:5])
