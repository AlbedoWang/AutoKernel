"""T0.1 front-end audit, CPU-only read-only check (no GPU): every op of the traced TorchTitan step (check_trace.py's
trace, --compat probe) in program order -- phase, kind, fn, its inputs with their producers' (kind, fn) and phase, its
outputs with axes -- so the backward chains of the norms, the SwiGLU, the RoPE and the residual stream can be read
off the graph."""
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

    def src(t):
        p = g.producer(t)
        if p is None:
            return dict(t=t, axes=list(g.tensors[t].axes), role=g.tensors[t].role)
        return dict(t=t, axes=list(g.tensors[t].axes), by=p.name, kind=p.kind, fn=p.spec.get("fn"), phase=p.phase)
    rows = [dict(op=o.name, phase=o.phase, kind=o.kind, fn=o.spec.get("fn"), contract=list(o.contract_axes),
                 inputs=[src(t) for t in o.inputs], outputs={t: list(g.tensors[t].axes) for t in o.outputs},
                 saved=list(g.saved.get(o.name, ())))
            for o in g.ops]
    json.dump(dict(argv=sys.argv, ops=rows, outputs=list(g.outputs)), open(a.out, "w"), indent=1, default=str)
    for r in rows:
        ins = ", ".join(f"{i['t']}<{i.get('kind', i.get('role'))}:{i.get('fn')}>" for i in r["inputs"])
        print(f"{r['phase']} {r['op']} {r['kind']}:{r['fn']} [{ins}] -> {list(r['outputs'])} c={r['contract']}")


if __name__ == "__main__":
    main()
