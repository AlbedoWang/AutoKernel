"""Follow-up A: the per-op layout table of one of our plans (a twostage/export_plans.py record): for every norm (rowwise),
linear (einsum) and attention op the plan computes -- its iteration split (the family's digits: an axis per mesh dim),
the weights it reads with their start layout (the program's params; "where read" when absent), and for each operand the
movement the plan's S1 schedule does into it (the S1 nodes: "ce <tensor> src->dst" copy-engine copies, counted, and
their bytes from the move tasks; "nccl:<kind> <tensor>" collectives) and whether its output is a partial sum (merge
tasks).  Rows with the op's traced inputs / outputs, so they can be set next to TorchTitan's sharding configs.
usage: python -P layout_table.py PLAN.json   (README section 5 environment; the case's full-size graph)"""
import json
import sys
from collections import Counter, defaultdict

from proto.ir_study.common.cases import case, leaves


def main(path):
    rec = json.load(open(path))
    cs = case(rec["case"], "full")
    g = cs.g
    fams = {f["op"]: f for f in rec["program"]["families"]}
    params = {w: d for w, d in rec["program"]["params"]}
    nodes = rec["s1"]["nodes"]
    ce = Counter(n["name"].split()[1] for n in nodes if n["kind"] == "ce")
    nccl = defaultdict(list)
    for n in nodes:
        if n["kind"] == "nccl":
            kind, t = n["name"].split()[:2]
            nccl[t].append(kind)
    moved = defaultdict(int)                  # bytes moved per tensor, all devices (a box lists its cut axes only)
    elem = {"bf16": 2, "fp32": 4, "f32": 4}
    for t in rec["plan"]["tasks"]:
        if t["kind"] == "move":
            cut = {a: sum(hi - lo for lo, hi in ivs) for a, ivs in t["box"]}
            n = 1
            for a in leaves(g, t["tensor"]):
                n *= cut.get(a, g.axes[a].size)
            moved[t["tensor"]] += n * elem.get(g.tensors[t["tensor"]].dtype, 2)
    merges = Counter(t["tensor"] for t in rec["plan"]["tasks"] if t["kind"] == "merge")
    print(f"## {rec['case']} {rec['mesh']} {rec['name']} ({'fused' if rec.get('fused') else 'unfused'}), S1 "
          f"{rec['s1']['makespan'] * 1e3:.3f} ms")
    print("| op | kind | split (axis x n @ mesh dim) | weights read: start | operand movement into the op | output |\n"
          "|---|---|---|---|---|---|")
    for op in cs.ops:
        if op not in fams:
            continue
        o = g.op_by_name(op)
        if o.kind not in ("einsum", "attention", "rowwise"):
            continue
        f = fams[op]
        split = " / ".join(f"{d['axis']} x{d['n']} @{d['role']}" for d in f["digits"]) or "none"
        ws = [t for t in o.inputs if t in cs.params]
        wtxt = "; ".join(f"{w.replace('layer_', '')}: " + ("/".join(f"{d['axis']}x{d['n']}" for d in params[w])
                                                           if w in params else "where read") for w in ws) or "-"
        mv = []
        for t in dict.fromkeys(o.inputs):
            src = cs.class_of.get(t, t)
            for name in {t, src}:
                if ce.get(name):
                    mv.append(f"{name.replace('layer_', '')}: {ce[name]} CE copies, "
                              f"{moved[name] / 8 / 2**20:.1f} MiB per device")
                for k in nccl.get(name, ()):
                    mv.append(f"{name}: {k}")
        outs = []
        for t in o.outputs:
            c = cs.class_of.get(t, t)
            if merges.get(c):
                outs.append(f"{c} partial -> " + (", ".join(nccl.get(c, [])) or "CE + merge"))
        print(f"| {op} | {o.kind}{':' + o.spec['fn'] if o.spec.get('fn') else ''} | {split} | {wtxt} | "
              f"{'; '.join(mv) or 'none'} | {'; '.join(outs) or 'complete'} |")
    print("\nCE copies per moved tensor (all ops): " + ", ".join(f"{t.replace('layer_', '')} {n}" for t, n in ce.items()))


if __name__ == "__main__":
    main(sys.argv[1])
