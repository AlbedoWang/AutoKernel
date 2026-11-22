"""Diff two corpus_lower.py outputs (checkpoint vs HEAD): per plan, the lowering status, and for plans both lower, the
task list -- (kind, seg, issue_seg, stream, deps, the op / tensor / buffer arguments) -- level by level, so each
difference can be attributed (PLAN_redesign §6 P1).

    python corpus_compare.py old.jsonl new.jsonl [--show N]"""
import argparse
import collections
import json


def load(p):
    return {r["plan"]: r for r in map(json.loads, open(p))}


def tasks(prog):
    return prog.get("tasks", [])


KIND = {"serial": "steps"}       # the mesh-serial executor's task kind was renamed (one StepProgram executor)
DERIVED = ("frag",)              # HEAD records the constructed fragment on the task (the same decision, derived data)


def coarse(t):
    a = t.get("args", {})
    ops = a.get("ops") or ([a["op"]] if "op" in a else [])
    return (KIND.get(t["kind"], t["kind"]), t["seg"], t["issue_seg"], t["stream"], tuple(ops),
            a.get("tensor") or a.get("impl") or "")


def fine(t, bufs):
    a = {k: v for k, v in t.get("args", {}).items() if k not in DERIVED}
    def b(x):
        return bufs.get(x, x) if isinstance(x, str) else x
    for k in ("ins", "outs", "rread", "workspace", "views"):
        if isinstance(a.get(k), dict):
            a[k] = {n: b(v) for n, v in sorted(a[k].items())}
    for k in ("src", "dst"):
        if k in a:
            a[k] = b(a[k])
    return (coarse(t), json.dumps(a, sort_keys=True, default=str))


def buffer_names(prog):
    return {x["id"]: (x.get("tensor"), tuple(x.get("shape", ())), x.get("dtype"), x.get("space")) for x in prog.get("buffers", [])}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("old")
    ap.add_argument("new")
    ap.add_argument("--show", type=int, default=3)
    ap.add_argument("--semantic", action="store_true")
    a = ap.parse_args()
    old, new = load(a.old), load(a.new)
    if a.semantic:
        semantic_report(old, new, a.show)
        return
    status = collections.Counter()
    errs = collections.defaultdict(list)
    diffs = collections.defaultdict(list)
    for p in sorted(set(old) | set(new)):
        o, n = old.get(p, {}), new.get(p, {})
        so, sn = o.get("status", "missing"), n.get("status", "missing")
        status[(so, sn)] += 1
        if so == "ok" and sn != "ok":
            errs[(n.get("where"), (n.get("error") or "")[:120])].append(p)
        if so == sn == "ok":
            to, tn = tasks(o["program"]), tasks(n["program"])
            if [coarse(t) for t in to] != [coarse(t) for t in tn]:
                diffs["coarse"].append(p)
            elif [fine(t, buffer_names(o["program"])) for t in to] != [fine(t, buffer_names(n["program"])) for t in tn]:
                diffs["args"].append(p)
            elif sorted(map(str, buffer_names(o["program"]).values())) != sorted(map(str, buffer_names(n["program"]).values())):
                diffs["buffers"].append(p)
            else:
                diffs["same"].append(p)
    print("status (old, new):", dict(status))
    print("both ok:", {k: len(v) for k, v in diffs.items()})
    print("\nnewly failing, by site:")
    for (where, msg), ps in sorted(errs.items(), key=lambda kv: -len(kv[1])):
        print(f"  {len(ps):4d} {where} {msg}")
        for p in ps[:a.show]:
            print("        ", p)
    for kind in ("coarse", "args", "buffers"):
        for p in diffs.get(kind, [])[:a.show]:
            to, tn = tasks(old[p]["program"]), tasks(new[p]["program"])
            print(f"\n[{kind}] {p}: {len(to)} vs {len(tn)} tasks")
            co, cn = [coarse(t) for t in to], [coarse(t) for t in tn]
            for i, (x, y) in enumerate(zip(co, cn)):
                if x != y:
                    print("   first coarse diff at", i, "\n     old", x, "\n     new", y)
                    break
            else:
                if len(co) != len(cn):
                    print("   extra:", (co if len(co) > len(cn) else cn)[min(len(co), len(cn)):][:3])
                bo, bn = buffer_names(old[p]["program"]), buffer_names(new[p]["program"])
                for x, y in zip(to, tn):
                    fx, fy = fine(x, bo), fine(y, bn)
                    if fx != fy:
                        print("   first args diff:", fx[0], "\n     old", fx[1][:600], "\n     new", fy[1][:600])
                        break


def semantic(prog):
    """a granularity-free view: the multiset of (op, seg) executions and (tensor, seg, issue, stream) standalone
    transfers; a chunked gather executed inside its consumer's step program (HEAD) or as ce_chunk tasks next to op
    chunks (checkpoint) counts once per consumer op as ('absorbed', tensor, seg)"""
    out = collections.Counter()
    for t in tasks(prog):
        a, k = t.get("args", {}), t["kind"]
        ops = a.get("ops") or ([a["op"]] if "op" in a else [])
        if k in ("barrier", "flag_reset", "ce_chunk", "signal_peers") or (k == "steps" and a.get("program") == "gather" and not ops):
            continue                    # protocol, and stream-gather copies (ce_chunk -> a gather StepProgram copy)
        if k in ("push_block", "wait_flags", "rs_add"):
            continue                    # a pushed reduce-scatter: checked below as a scatter program of its producer
        frag = a.get("frag") or {}
        if ops and ((frag.get("steps") or {}).get("source") == "scatter"):
            out[("pushed", tuple(ops), t["seg"])] = 1
        if ops:
            out[("op", tuple(ops), t["seg"])] = 1          # executed (in one task or in chunks)
            if k == "op_chunk" and t["id"].endswith("#0") and "row_chunk" in a:
                out[("absorbed", a["row_chunk"]["G"].split("@")[0][2:], t["seg"])] += 1
            if "edge" in a and isinstance(a.get("G"), str):
                out[("absorbed", a["G"].split("@")[0][2:], t["seg"])] += 1
        elif a.get("tensor"):
            out[("xfer", a["tensor"], t["seg"], t["issue_seg"], t["stream"])] += 1
        else:
            out[("other", k, t["seg"])] += 1
    return +out


def pushed_producers(prog):
    """ops whose output a push-chunked reduce-scatter delivers: (checkpoint) push_block tasks after the op's chunks"""
    out, last = set(), None
    for t in tasks(prog):
        a = t.get("args", {})
        if t["kind"] == "op_chunk":
            last = (a.get("op"), t["seg"])
        elif t["kind"] == "push_block" and last is not None:
            out.add(("pushed", (last[0],), last[1]))
    return out


def semantic_report(old, new, show):
    cats = collections.Counter()
    examples = collections.defaultdict(list)
    for p in sorted(set(old) & set(new)):
        if old[p].get("status") != "ok" or new[p].get("status") != "ok":
            continue
        so, sn = semantic(old[p]["program"]), semantic(new[p]["program"])
        so.update(dict.fromkeys(pushed_producers(old[p]["program"]), 1))
        if so == sn:
            cats["same"] += 1
            continue
        lost, gained = so - sn, sn - so
        key = (tuple(sorted({x[0] for x in lost})), tuple(sorted({x[0] for x in gained})))
        cats[key] += 1
        if len(examples[key]) < show:
            examples[key].append((p, sorted(lost)[:4], sorted(gained)[:4]))
    print("\nsemantic (lost kinds, gained kinds):")
    for k, n in cats.most_common():
        print(f"  {n:4d} {k}")
        for p, lost, gained in examples.get(k, ()):
            print(f"        {p}\n          lost   {lost}\n          gained {gained}")


if __name__ == "__main__":
    main()
