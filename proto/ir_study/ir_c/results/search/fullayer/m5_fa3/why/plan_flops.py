"""Contraction FLOPs per device of a plan (from its compute tasks' regions and the traced case graph), split into ops
before / after the attention op in graph order, and the redundancy factor sum-over-devices / full-op FLOPs.
usage (repo root): python plan_flops.py PLAN_JSON DEVICE"""
import json, math, sys
from collections import defaultdict
from proto.ir_study.common.cases import case

p = json.load(open(sys.argv[1])); dev = int(sys.argv[2])
cs = case(p["case"], "full"); g = cs.g
order = {o.name: i for i, o in enumerate(g.ops)}
att = min(i for n, i in order.items() if g.op_by_name(n).kind == "attention")
size = lambda a: getattr(g.axes[a], "size", None) or len(g.axes[a])          # noqa: E731
per_op_dev, per_op_all = defaultdict(float), defaultdict(float)
for t in p["plan"]["tasks"]:
    if t["kind"] != "compute":
        continue
    o = g.op_by_name(t["op"])
    if o.kind == "attention" or not o.contract_axes:
        continue
    reg = {a: sum(hi - lo for lo, hi in iv) for a, iv in t["region"]}
    f = 2 * math.prod(reg.get(a, size(a)) for a in o.iter_axes)
    per_op_all[o.name] += f
    if t["dev"] == dev:
        per_op_dev[o.name] += f
full = {n: 2 * math.prod(size(a) for a in g.op_by_name(n).iter_axes) for n in per_op_all}
print(f"{p['case']} {p['name']} device {dev}; attention op index {att}")
print("op | phase | device GFLOP | full GFLOP | device share | sum-over-devices / full")
tot = defaultdict(float)
for n in sorted(per_op_all, key=order.get):
    ph = "pre" if order[n] < att else "post"
    tot[ph] += per_op_dev[n]
    print(f"{n} | {ph} | {per_op_dev[n] / 1e9:.1f} | {full[n] / 1e9:.1f} | {per_op_dev[n] / full[n]:.4f} | "
          f"{per_op_all[n] / full[n]:.3f}")
print("device contraction GFLOP by phase:", {k: round(v / 1e9, 1) for k, v in tot.items()})
