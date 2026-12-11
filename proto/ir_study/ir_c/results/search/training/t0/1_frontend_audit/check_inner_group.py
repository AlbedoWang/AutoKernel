"""T0.1 front-end audit, CPU-only read-only check (no GPU): which axes of the traced TorchTitan step's attention query
operand carry the INNER flag, and which ops make that axis a window / direct-sum axis (the tracer flags those INNER:
workloads/aten.py window / cat).  Same trace as check_trace.py (--compat probe)."""
import argparse
import json
import os
import sys

os.environ["CUDA_VISIBLE_DEVICES"] = ""
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--flavor", required=True)
    ap.add_argument("--layers", type=int, required=True)
    ap.add_argument("--seq", type=int, required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    from check_trace import compat_model_config
    compat_model_config()
    from autokernel.workloads.registry import workload
    g, _ = workload(dict(kind="torch", model="llama_train", flavor=a.flavor, L=a.layers, seq=a.seq, mesh=[8]))
    att = next(o for o in g.ops if o.kind == "attention")
    leaves = [x for ax in g.tensors[att.inputs[0]].axes for x in g.leaf_axes(ax)]
    flags = {x: dict(size=g.axes[x].size, flags=sorted(g.axes[x].flags)) for x in leaves}
    inner = [x for x in leaves if g.axes[x].has("inner")]
    makers = []
    for o in g.ops:
        spec = json.dumps(o.spec, default=str)
        hits = [x for x in inner if f'"{x}"' in spec]
        sums = [ax for t in o.inputs + o.outputs for ax in g.tensors[t].axes if g.axes[ax].sum_of
                and any(x in g.axes[ax].sum_of for x in inner)]
        if hits or sums:
            makers.append(dict(op=o.name, phase=o.phase, kind=o.kind, fn=o.spec.get("fn"), spec_hits=hits,
                               sum_axes=sorted(set(sums)), inputs={t: list(g.tensors[t].axes) for t in o.inputs},
                               outputs={t: list(g.tensors[t].axes) for t in o.outputs}))
    rec = dict(argv=sys.argv, attention=att.name, q=att.inputs[0], q_axes=list(g.tensors[att.inputs[0]].axes),
               leaf_flags=flags, inner=inner, makers=makers[:30], n_makers=len(makers),
               params={p: list(g.tensors[p].axes) for p in g.params})
    json.dump(rec, open(a.out, "w"), indent=1, default=str)
    print(json.dumps(rec, indent=1, default=str)[:7000])


if __name__ == "__main__":
    main()
