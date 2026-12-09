"""Step 3 D, part 8 (the two MILP fixes of 2026-12-09): re-price, with the code on the path, only the pairs the
fixed-program checks select -- for the 25 expert starts (d6/build.json) and the 9 programs of the D6 pools (d6/starts,
d6/nostart rows_) on the D6 space (the d6 pickle): a pair (t, i, j) is kept when one of the program's choices selects
producer class i (an option of the program, a weight start it fixes or any start of a weight it leaves free, the case
input) and one of its reader options has need class j (or j is the contract).  Each is priced once (FSpace._price, one
process), timed; with OUT_PICKLE the D6 space is saved with those pairs replaced (the others, which the fixed programs
cannot select, as D6 priced them).  Also every re-priced pair against the pickle's: how many differ and by how much
(blocking lag at its readers, busy).
usage: python -P d8_reprice.py PICKLE BUILD_JSON D6_STARTS_JSON D6_NOSTART_JSON OUT.json [OUT_PICKLE]
       (README section 5 environment)"""
import json
import math
import os
import sys
import time

from autokernel.price.machine import load
from proto.ir_study.common.cases import MESHES, case
from proto.ir_study.ir_c.factored import FSpace, _need_devices
from proto.ir_study.ir_c.price import CONTRACT


def _module(name):
    import importlib.util
    spec = importlib.util.spec_from_file_location(name, os.path.join(os.path.dirname(__file__), f"{name}.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


D5 = _module("d5_diag")
MESH = MESHES[0]


def programs(fs, cs, build, starts, nostart):
    """name -> (option per op, weight start index per weight)"""
    out = {}
    for name, st in json.load(open(build))["starts"].items():
        out[f"expert {name}"] = ({op: r for op, r in st["x"].items()}, dict(st["z"]))
    builders, seen = {}, set()
    for path, run in ((starts, "starts"), (nostart, "nostart")):
        for k, row in enumerate(json.load(open(path))["rows_"]):
            if row.get("s1") is None or row["signature"] in seen:
                continue
            seen.add(row["signature"])
            prog = D5.program(row["program"])
            pick = {f.op: D5.map_family(fs, builders, f)[0] for f in prog.families}
            place = {w: fs.placements[w].index(d) for w, d in prog.params if d in fs.placements[w]}
            out[f"pool {run} {k + 1} {row['signature']}"] = (pick, place)
    return out


def selected(fs, pick, place):
    keys = set()
    for t in fs.prod:
        prods = [i for i, srcs in fs.prod[t].items()
                 if any(kind == "op" and pick.get(name) == k or kind == "place" and place.get(name, k) == k
                        or kind not in ("op", "place") for kind, name, k in srcs)]
        needs = [j for j, users in fs.need[t].items()
                 if users[0][0] == CONTRACT or any(pick.get(c) == r for _, c, r in users)]
        keys |= {(t, i, j) for i in prods for j in needs if (t, i, j) in fs.pairs}
    return keys


def lag(fs, pr, j):
    """the pair's blocking lag (factored.FMILP.lags: min over the reader devices of max over Pair.latest)"""
    readers = _need_devices(j, math.prod(n for _, n in fs.mesh))
    src = pr.latest or {e for e, _ in pr.after_last}
    return min((max((pr.after_last.get((e, d), 0.0) for e in src), default=0.0) for d in readers), default=0.0)


def main(path, build, starts, nostart, out, out_pickle=None):
    cs = case("C2", "full")
    m, tab = load("h100x8")
    fs = FSpace.load(path, cs, m, tab)
    progs = programs(fs, cs, build, starts, nostart)
    keys = set()
    per = {}
    for name, (pick, place) in progs.items():
        ks = selected(fs, pick, place)
        per[name] = len(ks)
        keys |= ks
    keys = sorted(keys, key=str)
    old = {k: fs.pairs[k] for k in keys}
    secs, new = [], {}
    for k in keys:
        t0 = time.time()
        new[k] = fs._price(*k)
        secs.append(time.time() - t0)
    diff = []
    for k in keys:
        a, b = old[k], new[k]
        la, lb = lag(fs, a, k[2]), lag(fs, b, k[2])
        if a.after_last != b.after_last or a.busy != b.busy or getattr(a, "step", None) != getattr(b, "step", None):
            diff.append(dict(pair=[str(x)[:60] for x in k], lag_old=la * 1e6, lag_new=lb * 1e6,
                             step_old=None if getattr(a, "step", None) is None else a.step * 1e6,
                             step_new=None if getattr(b, "step", None) is None else b.step * 1e6,
                             busy_equal=a.busy == b.busy))
    res = dict(programs=per, pairs=len(keys), seconds=sum(secs), seconds_per_pair=sum(secs) / max(len(keys), 1),
               differ=len(diff), diffs=sorted(diff, key=lambda x: -(x["lag_new"] - x["lag_old"])))
    if out_pickle:
        fs.pairs.update(new)
        fs.own = {(t, i): pr.own for (t, i, _), pr in fs.pairs.items() if pr.own}
        t0 = time.time()
        fs.save(out_pickle)
        res["saved"] = out_pickle
        res["save_seconds"] = time.time() - t0
    json.dump(res, open(out, "w"), indent=1, default=str)
    print(f"{len(progs)} programs, {len(keys)} pairs selected (per program: min {min(per.values())}, max "
          f"{max(per.values())}); priced in {res['seconds']:.1f} s, {res['seconds_per_pair'] * 1e3:.2f} ms per pair "
          f"(one process); {len(diff)} differ from the pickle's"
          + (f"; saved {out_pickle}" if out_pickle else ""))
    print("largest blocking-lag changes (us; min over the reader devices of max over Pair.latest):")
    for x in res["diffs"][:15]:
        print(f"  {x['pair'][0][:24]} | lag {x['lag_old']:.1f} -> {x['lag_new']:.1f}; step {x['step_old']} -> "
              f"{x['step_new']}; busy equal {x['busy_equal']}")
    up = sum(x["lag_new"] > x["lag_old"] + 1e-9 for x in diff)
    down = sum(x["lag_new"] < x["lag_old"] - 1e-9 for x in diff)
    print(f"blocking lag up on {up}, down on {down}, equal on {len(diff) - up - down} of the differing pairs; busy "
          f"changed on {sum(not x['busy_equal'] for x in diff)}")


if __name__ == "__main__":
    main(*sys.argv[1:7])
