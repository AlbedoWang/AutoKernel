"""Need-ordered CE queues: price_all.py's old (HEAD's CE order) and new (need order) JSONs compared.
  acyclicity   every item priced in both; an error only in the new one (cost.schedule's cycle, or any) listed
  experts      per case x mesh the M0c strict baseline (fused: min of the fenced program at its final starts and the
               fence-free program at its own starts where M0c checked it), old vs new, the top 10 by old strict S1,
               fused and unfused, and the new ranking's top 3
  m3_final     per case x mesh search_1 / expert_best / static_default with and without their fence, fused and
               unfused, old vs new; the fence delta (without - with) old vs new
  measured     every plan the H100 executed (unfused as executed) old vs new S1, and per case x mesh the Spearman rank
               correlation of the measured times (h100_anchor/execute.py timing.jsonl rows: m4_prep, m4_final
               final_C4_2x4, consolidated) with the old and the new S1, per batch and pooled
usage: python3 compare.py OLD.json NEW.json"""
import glob
import json
import os
import sys
from collections import defaultdict

F = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
BATCHES = {"m4_prep b1_C4_2x4": ("m4_prep/box/out/b1_C4_2x4", "m4_prep/plans"),
           "m4_prep b2_C6_2x4": ("m4_prep/box/out/b2_C6_2x4", "m4_prep/plans"),
           "final_C4_2x4": ("m4_final/box/out/final_C4_2x4", "m4_final/plans/C4_2x4"),
           "consolidated": ("m4_final/box/out/consolidated", "m4_final/plans/consolidated/*")}


def s1(res, key, sub):
    x = res.get(key, {}).get("prices", {}).get(sub)
    return None if x is None or "error" in x else x["s1_ms"]


def ranks(xs):
    order = sorted(range(len(xs)), key=lambda i: xs[i])
    r = [0.0] * len(xs)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and xs[order[j + 1]] == xs[order[i]]:
            j += 1
        for k in range(i, j + 1):
            r[order[k]] = (i + j) / 2 + 1
        i = j + 1
    return r


def spearman(a, b):
    ra, rb = ranks(a), ranks(b)
    n = len(a)
    ma, mb = sum(ra) / n, sum(rb) / n
    cov = sum((x - ma) * (y - mb) for x, y in zip(ra, rb))
    va, vb = sum((x - ma) ** 2 for x in ra), sum((y - mb) ** 2 for y in rb)
    return cov / (va * vb) ** 0.5 if va and vb else float("nan")


def f3(x):
    return "-" if x is None else f"{x:.3f}"


def main(old_path, new_path):
    old, new = json.load(open(old_path)), json.load(open(new_path))
    print(f"## acyclicity: {len(new)} items, {sum(len(v['prices']) for v in new.values())} pricings")
    only_new = {k: {s: x["error"] for s, x in v["prices"].items() if "error" in x and "error" not in
                    old.get(k, {}).get("prices", {}).get(s, {"error": ""})} for k, v in new.items()}
    only_new = {k: v for k, v in only_new.items() if v}
    both = {k: [s for s, x in v["prices"].items() if "error" in x] for k, v in new.items()}
    both = {k: v for k, v in both.items() if v and k not in only_new}
    cyc = sum("cycle" in e for v in only_new.values() for e in v.values())
    print(f"errors only under the new order: {len(only_new)} items ({cyc} cycle messages); errors under both: "
          f"{len(both)}")
    for k, v in list(only_new.items())[:20]:
        print(f"    {k}: {v}")
    for k, v in list(both.items())[:10]:
        print(f"    (both) {k}: {v}")
    print("\n## experts: M0c strict baselines, old -> new (ms), top 10 by old strict S1")
    by = defaultdict(dict)
    for k in new:
        kind, t, name = k.split("|", 2)
        if kind.startswith("expert"):
            sub = "fenced|{}" if kind == "expert" else "fence-free|{}"
            for pipe in ("fused", "unfused"):
                for side, res in (("old", old), ("new", new)):
                    v = s1(res, k, sub.format(pipe))
                    cur = by[t].setdefault(name, {}).get((side, pipe))
                    if v is not None and (cur is None or v < cur):
                        by[t][name][(side, pipe)] = v
    for t, rows in by.items():
        top = sorted(rows.items(), key=lambda kv: kv[1].get(("old", "fused"), 1e9))[:10]
        newtop = sorted(rows.items(), key=lambda kv: kv[1].get(("new", "fused"), 1e9))[:3]
        print(f"\n{t}: expert | fused old -> new (delta) | unfused old -> new (delta)")
        for name, v in top:
            fo, fn, uo, un = (v.get(x) for x in (("old", "fused"), ("new", "fused"), ("old", "unfused"),
                                                ("new", "unfused")))
            print(f"    {name} | {f3(fo)} -> {f3(fn)} ({fn - fo:+.3f}) | {f3(uo)} -> {f3(un)} ({un - uo:+.3f})")
        print(f"    new fused top 3: {[(n, round(v[('new', 'fused')], 3)) for n, v in newtop]}")
    print("\n## m3_final programs, old -> new (ms); fence delta = without fence - with fence")
    for k in sorted(x for x in new if x.startswith("m3_final|")):
        _, t, name = k.split("|")
        cells = []
        for pipe in ("fused", "unfused"):
            vals = {(side, fence): s1(res, k, f"{fence}|{pipe}") for side, res in (("old", old), ("new", new))
                    for fence in ("fenced", "fence-free")}
            d = {side: (vals[(side, "fence-free")] - vals[(side, "fenced")]
                        if None not in (vals[(side, "fence-free")], vals[(side, "fenced")]) else None)
                 for side in ("old", "new")}
            cells.append(f"{pipe}: with fence {f3(vals[('old', 'fenced')])} -> {f3(vals[('new', 'fenced')])}, without "
                         f"{f3(vals[('old', 'fence-free')])} -> {f3(vals[('new', 'fence-free')])}, fence delta "
                         f"{f3(d['old'])} -> {f3(d['new'])}")
        print(f"  {t} {name}: " + "; ".join(cells))
    print("\n## measured plans: S1 (unfused, as executed) old -> new, measured ms; Spearman per batch and pooled")
    pooled = defaultdict(list)
    for bname, (bdir, pdir) in BATCHES.items():
        rows = [json.loads(line) for line in open(os.path.join(F, bdir, "timing.jsonl"))]
        files = {os.path.basename(p): p for p in glob.glob(os.path.join(F, pdir, "*.json"))}
        data = []
        for r in rows:
            p = files[r["plan"]]
            d = json.load(open(p))
            key = f"measured|{os.path.relpath(p, F)}"
            so, sn = s1(old, key, "as executed|unfused"), s1(new, key, "as executed|unfused")
            t = f"{d['case']}_{d['mesh']}"
            data.append((t, r["plan"], r["ms"], so, sn))
            pooled[t].append((r["ms"], so, sn))
            print(f"    {bname} {r['plan']}: measured {r['ms']:.3f}; S1 {f3(so)} -> {f3(sn)}")
        for t in sorted({x[0] for x in data}):
            xs = [x for x in data if x[0] == t]
            if len(xs) > 2:
                m = [x[2] for x in xs]
                print(f"  {bname} {t}: n {len(xs)}, Spearman(measured, S1) old {spearman(m, [x[3] for x in xs]):.3f}, "
                      f"new {spearman(m, [x[4] for x in xs]):.3f}")
    for t, xs in pooled.items():
        m = [x[0] for x in xs]
        print(f"  pooled {t}: n {len(xs)}, Spearman(measured, S1) old {spearman(m, [x[1] for x in xs]):.3f}, new "
              f"{spearman(m, [x[2] for x in xs]):.3f}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
