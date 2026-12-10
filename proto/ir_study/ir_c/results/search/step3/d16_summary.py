"""Step 3 D, part 16 (step 5's extra items, from saved files only; nothing solved or priced): per re-ranked row of
RUN_JSON (d4_solve.py: the pool's top 20 by MILP T plus every mapped start, re-ranked by S1) the attention op its
program computes (the op of kind attention among its families) with its form from FORMS_LOG
(h100_anchor/proposal_mla/forms.log: A / B / C hold a latent score or value part -- absorbed --, D the split naive
form; an attention op it does not list is the plain form), whether the row comes from the pool, from starts or both;
the best row with an absorbed attention over pool and starts; whether any pool row uses one.
usage: python -P d16_summary.py RUN_JSON FORMS_LOG  (README section 5 environment)"""
import json
import re
import sys

from proto.ir_study.common.cases import case


def main(run, forms_log):
    cs = case("C5", "full")
    att = [op for op in cs.ops if cs.g.op_by_name(op).kind == "attention"]
    forms = {}
    for line in open(forms_log):
        mt = re.match(r"^\s+(\S+)\s+([A-D]) (score .*)$", line)
        if mt and mt.group(1) in att:
            forms[mt.group(1)] = (mt.group(2), mt.group(3), "latent" in mt.group(3))
    plain = [op for op in att if op not in forms]
    rows = json.load(open(run))["rows_"]
    out = []
    for k, r in enumerate(rows, 1):
        ops = {f["op"] for f in r["program"]["families"]}
        a = sorted(ops & set(att))
        src = (["pool"] if r.get("pool_index") is not None else []) + (["start: " + ", ".join(r["starts"])]
                                                                         if r.get("starts") else [])
        out.append(dict(rank=k, signature=r["signature"], milp=r["milp"], s1=r.get("s1"), attention=a,
                        form=[forms.get(x, ("plain", "", False))[0] for x in a],
                        absorbed=any(forms.get(x, ("", "", False))[2] for x in a), source="; ".join(src)))
    print(f"attention ops of C5: {att}; forms (forms.log): {forms}; plain: {plain}\n")
    print("| S1 rank | MILP ms | S1 ms | signature | attention op (form) | absorbed | from |\n" + "|---" * 7 + "|")
    for x in out:
        s1 = f"{x['s1'] * 1e3:.3f}" if x["s1"] is not None else "n/a"
        print(f"| {x['rank']} | {x['milp'] * 1e3:.3f} | {s1} | {x['signature']} | "
              f"{', '.join(f'{a} ({f})' for a, f in zip(x['attention'], x['form']))} | "
              f"{x['absorbed']} | {x['source']} |")
    ab = [x for x in out if x["absorbed"] and x["s1"] is not None]
    best = min(ab, key=lambda x: x["s1"]) if ab else None
    pool_ab = [x for x in out if x["absorbed"] and x["source"].startswith("pool")]
    print(f"\nbest row with an absorbed attention: " + (f"rank {best['rank']} {best['signature']} "
          f"({best['attention']}, {best['source']}): MILP {best['milp'] * 1e3:.3f} ms, S1 {best['s1'] * 1e3:.3f} ms"
                                                       if best else "none"))
    print(f"pool rows with an absorbed attention: {len(pool_ab)} "
          f"{[(x['rank'], x['signature'], x['attention']) for x in pool_ab]}")
    json.dump(dict(rows=out, forms=forms, best_absorbed=best, pool_absorbed=pool_ab),
              open(run[:-5] + "_summary.json", "w"), indent=1)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
