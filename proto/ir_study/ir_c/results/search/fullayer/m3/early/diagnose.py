"""M3 early diagnosis: the search's #1 against the expert best of one run_twostage.py output (OUT.json: its `programs`
search_1 / expert_best, their macro programs, weight starts and blame hotspots k 5), on the full case.
  differences  per MacroOp present in either: the families' spatial digits (with zigzag), time digits, merge, routes;
               G' (choice) and fences; per weight the start axes
  reachable    per differing MacroOp by the current moves (lns.Moves), by rule:
                 contracting      spatial differs: M3_Swap reaches the expert's spatial iff it is one of the MacroOp's
                                  SpatialSpace options (spatial.macro_digits); time digits / routes / merge differ:
                                  M1_TimeRoute reaches them iff every time digit is a space.time_options choice over
                                  the macro's axes under the expert's spatial digits (cap divisibility, <= MAX_TIME
                                  levels) and the routes are space.route_options' -- one step each
                 non-contracting  spatial differs: M3_Reanchor sets exactly a neighbour's spatial: reachable now iff
                                  the expert's spatial is a neighbour's spatial in the #1, after that neighbour's own
                                  move iff it is the neighbour's expert spatial, else not by these moves; zigzag only:
                                  M3_Zigzag flips a whole chain; time digits: only M2_Propagate from a contracting
                                  neighbour carrying them
                 G' / fences      no move changes them
                 weights          M4 (weight_coord_descent from the aligned init, a local optimum)
usage (README section 5 environment): python -P diagnose.py OUT.json"""
import json
import sys
from collections import defaultdict

from proto.ir_study.common.cases import MESH_NAMES, case
from proto.ir_study.ir_c import lns
from proto.ir_study.ir_c.coarsen import coarsen
from proto.ir_study.ir_c.ir import Digit, Family, is_spatial, timed
from proto.ir_study.ir_c.space import MAX_TIME, cap, time_options


def fam_of(d):
    digits = tuple(Digit(x["axis"], x["n"], x["role"], tuple(x["shift"]), x["zigzag"]) for x in d["digits"])
    return Family(d["op"], digits, d["merge"], d["kernel"], tuple(tuple(r) for r in d["routes"]))


def spatial(f):
    return tuple(d for d in f.digits if is_spatial(d))


def show(f):
    if f is None:
        return "absent"
    sp = " ".join(f"{d.axis}/{d.n}@{d.role}{'z' if d.zigzag else ''}" for d in spatial(f)) or "replicated"
    tm = " ".join(f"{d.axis}/{d.n}@{d.role}{'<' + ','.join(map(str, d.shift)) if d.shift else ''}"
                  for _, d in timed(f.digits))
    return sp + (f" | time {tm}" if tm else "") + (f" | merge {f.merge}" if f.merge != "consumer" else "") + \
        (f" | routes {dict(f.routes)}" if f.routes else "")


def m1_reaches(mv, mc, fe):
    """fe's time digits, routes and merge one M1_TimeRoute draw away (from fe's spatial digits)"""
    sp = spatial(fe)
    times = [d for _, d in timed(fe.digits)]
    if len(times) > MAX_TIME or len(sp) + len(times) != len(fe.digits):
        return False
    used = defaultdict(lambda: 1)
    for d in sp:
        used[d.axis] *= d.n
    for d in times:
        if (d.axis, d.n, d.shift) not in time_options(list(mc.axes), sp) or cap(mv.g, d.axis) % (used[d.axis] * d.n):
            return False
        used[d.axis] *= d.n
    opts = mv.route_options(mc, fe.digits)
    return all(r in opts.get(t, ()) for t, r in fe.routes)


def main(path):
    rec = json.load(open(path))
    cs = case(rec["case"], rec["size"])
    mesh = MESH_NAMES[rec["mesh"]]
    cg = coarsen(cs)
    mv = lns.Moves(cg, mesh)
    P = rec["programs"]
    S = {f["op"]: fam_of(f) for f in P["search_1"]["macro_program"]["families"]}
    X = {f["op"]: fam_of(f) for f in P["expert_best"]["macro_program"]["families"]}
    print(f"{rec['case']} {rec['mesh']}: search #1 {P['search_1']['s1_ms']:.3f} ms ({P['search_1']['signature']}) vs "
          f"expert best {P['expert_best']['s1_ms']:.3f} ms ({P['expert_best']['signature']}); gap "
          f"{(P['search_1']['s1_ms'] / P['expert_best']['s1_ms'] - 1) * 100:+.2f}%")
    for k in ("choice", "fences"):
        a, b = P["search_1"]["macro_program"][k], P["expert_best"]["macro_program"][k]
        print(f"{k}: #1 {a} / expert {b}{'' if a == b else '   <- differs; no move changes it'}")
    print("\nper MacroOp (case order): #1 | expert | reachable by the current moves")
    rows = []
    for mc in cg.macros:
        fs, fe = S.get(mc.name), X.get(mc.name)
        if fs is None and fe is None:
            continue
        if fs is None or fe is None:
            rows.append((mc.name, show(fs), show(fe), "present in one program only (G')"))
            continue
        if (fs.digits, fs.merge, dict(fs.routes)) == (fe.digits, fe.merge, dict(fe.routes)):
            continue
        why = []
        if mc.is_contracting:
            if spatial(fs) != spatial(fe):
                why.append("M3_Swap: " + ("yes" if spatial(fe) in mv.options(mc.name) else "NO (not a SpatialSpace "
                                                                                      "option)"))
            if timed(fs.digits) != timed(fe.digits) or fs.merge != fe.merge or dict(fs.routes) != dict(fe.routes):
                why.append("M1_TimeRoute: " + ("yes" if m1_reaches(mv, mc, fe) else "NO"))
        else:
            near = sorted(x for x in mv.up[mc.name] | mv.down[mc.name] if x in S)
            if [(d.axis, d.n, d.role) for d in spatial(fs)] != [(d.axis, d.n, d.role) for d in spatial(fe)]:
                now = [x for x in near if spatial(S[x]) == spatial(fe)]
                later = [x for x in near if x in X and spatial(X[x]) == spatial(fe)]
                why.append("M3_Reanchor: " + (f"yes, now (neighbour {now[0]})" if now else
                                              f"after {later[0]} moves" if later else "NO (no neighbour has it)"))
            elif spatial(fs) != spatial(fe):
                why.append("M3_Zigzag: chain flip")
            if timed(fs.digits) != timed(fe.digits):
                src = [x for x in near if cg.macro_by_name[x].is_contracting and x in X and timed(X[x].digits)]
                why.append("M2_Propagate: " + (f"from {src}" if src else "NO (no contracting neighbour has time "
                                                                          "digits in the expert)"))
        rows.append((mc.name, show(fs), show(fe), "; ".join(why)))
    for r in rows:
        print(f"  {r[0]}: {r[1]}  ||  {r[2]}  ||  {r[3]}")
    ws, we = dict((w, tuple(a)) for w, a in P["search_1"]["starts"]), dict((w, tuple(a)) for w, a in
                                                                            P["expert_best"]["starts"])
    diff = sorted(w for w in set(ws) | set(we) if ws.get(w) != we.get(w))
    print(f"\nweight starts differing ({len(diff)} of {len(set(ws) | set(we))}; M4 sets them):")
    for w in diff:
        print(f"  {w}: #1 {ws.get(w)} | expert {we.get(w)}")
    for name in ("search_1", "expert_best"):
        h = P[name]["hotspots"]
        print(f"\nhotspots of {name} (k 5, ms): edges " +
              "; ".join(f"{e} {s * 1e3:.3f}" for e, s, _ in h["edges"]) + " | ops " +
              "; ".join(f"{o} {s * 1e3:.3f}" for o, s in h["ops"]) + " | weights " +
              "; ".join(f"{w} {s * 1e3:.3f}" for w, s, _ in h["weights"]))
    json.dump(dict(rows=rows, weights=diff), open(path.replace(".json", "_diagnosis.json"), "w"), indent=1)


if __name__ == "__main__":
    main(sys.argv[1])
