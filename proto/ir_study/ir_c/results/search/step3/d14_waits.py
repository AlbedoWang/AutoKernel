"""Step 3 D, part 14 (post-processing of d14_diag.py's files; nothing priced or solved): per program NAME,
  - waits_NAME.csv: every launch on the critical device with a wait (cost.py:764's blame): the transfer it waited for
    (the chain's first link, a dependence), that transfer's issue time (its data-ready time: the latest finish of its
    dependences, from timeline_NAME.csv), its start, how long it queued (start - ready) and behind which transfers (the
    chain's further links: name, queue resource, seconds), its duration and finish, and the launch's start;
  - split A (the user's classes by the waited edge, as d14_diag.py classed each link) and split B (each link classed by
    the edge of the transfer that ran: (a) a tensor an attention op reads or writes, (b) a tensor of an edge with
    pipe / overlap 1, weights, other -- (b) tested first), both with their closure against
    Report.breakdown["wait_comm"];
  - class (c) by the tensor that ran, by queue resource, and by whether that transfer went into d*;
  - the CE busy into d* (Report.breakdown["ce"]) per tensor, closure.
usage: python -P d14_waits.py DIR NAME...  (DIR: d14_diag.py's output directory; README section 5 environment)"""
import csv
import json
import os
import re
import sys
from collections import defaultdict

from proto.ir_study.common.cases import case


def main(d, names):
    cs = case("C5", "full")
    out = {}
    for name in names:
        r = json.load(open(os.path.join(d, f"diag_{name}.json")))
        tl = {int(row["node"]): row for row in csv.DictReader(open(os.path.join(d, f"timeline_{name}.csv")))}
        b, dstar = r["s1_breakdown"], r["dstar"]
        pipe_t = {k.split("|")[0] for k in list(r["gates"]["pipe"]) + list(r["gates"]["overlap"])}
        att = [op for op in r["families"] if cs.g.op_by_name(op).kind == "attention"]
        att_t = {t for op in att for t in cs.g.op_by_name(op).inputs} | \
            {cs.class_of[o] for op in att for o in cs.g.op_by_name(op).outputs}
        params = set(cs.params)
        rows, split_b, c_t, c_res, c_into = [], defaultdict(float), defaultdict(float), defaultdict(float), \
            defaultdict(float)
        for w in r["waits"]:
            if w["gap"] <= 1e-9 or not w["links"]:
                continue
            first = w["links"][0]
            node = tl.get(first["node"])
            behind = [f"{x['name']} [{x['link']}] {x['seconds']:.1f}" for x in w["links"][1:]]
            rows.append(dict(launch=w["launch"], ops="+".join(w["ops"]), prev_end=round(w["prev_end"], 3),
                             launch_start=round(w["start"], 3), gap=round(w["gap"], 3), waited_for=first["name"],
                             waited_kind=first["kind"], waited_class=first["cls"],
                             issued=round(float(node["ready"]), 3) if node else None,
                             transfer_start=round(first["start"], 3),
                             queued=round(first["start"] - float(node["ready"]), 3) if node else None,
                             transfer_dur=round(first["dur"], 3), transfer_finish=round(first["finish"], 3),
                             behind=" | ".join(behind)))
            for x in w["links"]:
                if x["cls"] == "wait devices":
                    continue
                t = x["tensor"]
                cls = "b" if t in pipe_t else "a" if t in att_t else "weights" if t in params else "other"
                split_b[cls] += x["seconds"]
                if x["cls"] == "c":
                    c_t[t] += x["seconds"]
                    c_res[x["link"]] += x["seconds"]
                    dst = int(re.search(r"->(\d+)$", x["name"]).group(1)) if "->" in x["name"] else None
                    c_into["into d*" if dst == dstar else "into another device"] += x["seconds"]
        with open(os.path.join(d, f"waits_{name}.csv"), "w", newline="") as f:
            wr = csv.DictWriter(f, fieldnames=list(rows[0]))
            wr.writeheader()
            wr.writerows(rows)
        sa = r["wait_split"]
        tot_a = sum(sa.get(k, 0.0) for k in ("a", "b", "c", "residual"))
        tot_b = sum(split_b.values())
        res = dict(wait_comm=b["wait_comm"], split_a={k: sa.get(k, 0.0) for k in ("a", "b", "c", "residual")},
                   split_a_sum=tot_a, split_b=dict(split_b), split_b_sum=tot_b, c_by_tensor=dict(c_t),
                   c_by_queue=dict(c_res), c_by_destination=dict(c_into), ce=b["ce"], ce_split=r["ce_split"],
                   ce_per_tensor=r["ce_per_tensor"], pipe_tensors=sorted(pipe_t), attention_tensors=sorted(att_t))
        out[name] = res
        print(f"## {name}: Report wait_comm {b['wait_comm']:.3f} us, ce {b['ce']:.3f} us (d* = {dstar})")
        print("  split A (by the waited edge): " + ", ".join(f"({k}) {v:.3f}" for k, v in res["split_a"].items()) +
              f"; sum {tot_a:.3f}; closure {tot_a - b['wait_comm']:.3e}")
        print("  split B (by the edge of the transfer that ran): " +
              ", ".join(f"{k} {v:.3f}" for k, v in sorted(split_b.items())) +
              f"; sum {tot_b:.3f}; closure {tot_b - b['wait_comm']:.3e}")
        print("  (c) by tensor: " + ", ".join(f"{k} {v:.1f}" for k, v in sorted(c_t.items(), key=lambda kv: -kv[1])))
        print("  (c) by queue: " + ", ".join(f"{k} {v:.1f}" for k, v in sorted(c_res.items(), key=lambda kv: -kv[1])))
        print("  (c) by destination: " + ", ".join(f"{k} {v:.1f}" for k, v in c_into.items()))
        print("  CE split: " + ", ".join(f"{k} {v:.3f}" for k, v in sorted(r["ce_split"].items())) +
              f"; sum {sum(r['ce_split'].values()):.3f}; closure {sum(r['ce_split'].values()) - b['ce']:.3e}")
        print("  CE per tensor: " + ", ".join(f"{k} {v:.1f}" for k, v in sorted(r["ce_per_tensor"].items(),
                                                                                   key=lambda kv: -kv[1])))
        print(f"  waiting launches: {len(rows)} (waits_{name}.csv)")
        for x in rows:
            print(f"    launch {x['launch']} {x['ops']}: gap {x['gap']:.1f} ({x['prev_end']:.1f} -> "
                  f"{x['launch_start']:.1f}); waited for {x['waited_for']} ({x['waited_class']}): issued "
                  f"{x['issued']}, start {x['transfer_start']}, queued {x['queued']}, dur {x['transfer_dur']}, "
                  f"finish {x['transfer_finish']}")
    json.dump(out, open(os.path.join(d, "waits.json"), "w"), indent=1)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
