"""Local patterns of the attention and the GEMMs in IR-0's space (space_count.py JSON: each op's structural signatures),
classified against the expert catalog of the study (README §3; common/catalog.py is not written yet, so the catalog's
local forms are stated here).  A signature is (per mesh dim the bound axis, the deferred-partial dims, the time loop
(axis, dims), partial rotation, kernel absorbs a move); Dist, chunks, movers, routes and implementations are dropped.
usage: families.py COUNT_JSON..."""
import ast
import json
import sys
from collections import Counter


def roles(d):
    rows = d["op_rows"]
    att = next(n for n, r in rows.items() if r["kind"] == "attention" and "N_" not in n)
    gemms = [n for n, r in rows.items() if r["kind"] == "einsum" and r["n_dots"] and not n.startswith("N_")]
    return att, gemms


def attention_family(sig, dims, h, q="s", k="s_k"):
    mp, _, ser, _, _ = sig
    bound = dict(mp)
    axes = [bound.get(u) for u in dims]
    every = tuple(dims)
    if ser is None:
        if axes == [h] * len(dims):
            return "Ulysses"
        if axes == [q] * len(dims):
            return "AG-KV"
    else:
        x, D = ser
        if axes == [q] * len(dims) and x == k and tuple(D) == every:
            return "ring"
        if axes == [k] * len(dims) and x == q and tuple(D) == every:
            return "pass-Q"
        if len(dims) == 2 and sorted(a for a in axes if a) == sorted([q, h]) and x == k \
                and tuple(D) == (next(u for u in dims if bound.get(u) == q),):
            return "USP"
    return None


def gemm_family(sig, dims):
    mp, _, ser, merge, moves = sig
    axes = {a for _, a in mp}
    if not mp and ser is None:
        return "replicated"
    if axes == {"s"} and len(mp) == len(dims) and ser is None:
        return "SP / FSDP"
    if len(mp) == len(dims) and len(axes) == 1 and "s" not in axes:
        if ser is None:
            return "TP (column / row)" + (" + absorbed gather / push" if moves else "")
        if ser[0] == "s" and tuple(ser[1]) == tuple(dims):
            return "async TP"
    return None


def main():
    for path in sys.argv[1:]:
        d = json.load(open(path))
        rows = d["op_rows"]
        att, gemms = roles(d)
        dims = ("u",) if d["mesh"] == "flat8" else ("a", "b")
        sigs = [ast.literal_eval(x) for x in rows[att]["signature_list"]]
        h = "k_proj_weight00"
        fam = Counter(attention_family(s_, dims, h) for s_ in sigs)
        print(f"== {d['mesh']} S {d['S']}: attention {att}: {len(sigs)} signatures, catalog {dict((k, v) for k, v in fam.items() if k)}, "
              f"outside the catalog {fam[None]}")
        outside = [s_ for s_ in sigs if attention_family(s_, dims, h) is None]
        full = [s_ for s_ in outside if len(s_[0]) == len(dims)]
        print(f"   outside with every mesh dim bound (no replicated compute): {len(full)}")
        kinds = Counter((tuple(a for _, a in s_[0]) or ("repl",), (s_[2][0], len(s_[2][1])) if s_[2] else None) for s_ in outside)
        print("   outside, by (bound axes, (serial axis, |dims|)):", dict(sorted(kinds.items(), key=str)))
        for g in gemms:
            gs = [ast.literal_eval(x) for x in rows[g]["signature_list"]]
            fam = Counter(gemm_family(s_, dims) for s_ in gs)
            bound = sum(1 for s_ in gs if gemm_family(s_, dims) is None and len(s_[0]) == len(dims))
            print(f"   {g}: {len(gs)} signatures, catalog {dict((k, v) for k, v in fam.items() if k)}, outside {fam[None]} "
                  f"({bound} with every mesh dim bound)")


if __name__ == "__main__":
    main()
