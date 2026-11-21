"""CPU check of plan JSONs (PLAN_next 7.1 acceptance, CPU half): every plan lowers to the runtime's task list, and for
every library attention leaf the implementation its price used (price/leaf: leaf_dispatch from the mesh tiling) is
the one the executor will call (runtime/lib: dispatch from the local shapes of the lowered buffers).
usage: python -m autokernel.tools.check_plans <plan.json>...      (exit status 1 on any mismatch or lowering error)"""
import json
import os
import sys

os.environ.setdefault("AK_MACHINE", "h100x8")
from autokernel.mesh.schedule import apply_recompute
from autokernel.runtime.dispatch import dispatch, leaf_dispatch
from autokernel.runtime.lower import lower
from autokernel.search import export
from autokernel.workloads.registry import workload


def main():
    tot, bad, impls, errs = 0, [], {}, []
    for pf in [a for a in sys.argv[1:] if os.path.basename(a) not in ("index.json", "_status.json", "_worklist.json")]:
        try:
            d = json.load(open(pf))
            g, _ = workload(d["workload"])
            asg = export.plan_from_json(d)
            g, asg = apply_recompute(g, asg)
            asg.kernels = d.get("kernels", [])
            pl = lower(g, asg, meta=dict(workload=d["workload"]))
        except Exception as e:  # noqa: BLE001
            errs.append((os.path.basename(pf), f"{type(e).__name__}: {e}"[:200]))
            continue
        bufs = {b.id: b for b in pl.buffers}
        for t in pl.tasks:
            if t.kind != "op":
                continue
            op = g.op_by_name(t.args["op"])
            if op.kind not in ("attention", "attention_bwd"):
                continue
            til = asg.tilings[op.name]
            qa, ka = op.spec.get("query_axis", "s"), op.spec.get("key_axis", "k")
            def loc(i, ax):
                tn = op.inputs[i]
                b = bufs[t.args["ins"][i]] if isinstance(t.args["ins"], list) else bufs[t.args["ins"][tn]]
                ren = op.spec.get("rename", {}).get(tn, {})             # the op's view of the tensor's axes (K: s -> k)
                axes = [ren.get(a, a) for a in g.tensors[tn].axes]
                return b.shape[axes.index(ax)] if ax in axes else None
            rows, keys = loc(0, qa), loc(1, ka)
            cp = bool(op.spec.get("causal")) and any(a == qa for _, a, _ in til.map) and rows is not None and keys is not None and rows < keys
            run, price = dispatch(g, op, rows, keys, cp), leaf_dispatch(g, op, til)
            tot += 1
            impls[price] = impls.get(price, 0) + 1
            if run != price:
                bad.append((os.path.basename(pf), op.name, price, run, rows, keys))
    print(f"attention leaves {tot}  implementations {impls}  mismatches {len(bad)}  lowering errors {len(errs)}")
    for b in bad[:20]:
        print("  MISMATCH", b)
    for e in errs[:20]:
        print("  ERROR", e)
    sys.exit(1 if (bad or errs) else 0)


if __name__ == "__main__":
    main()
