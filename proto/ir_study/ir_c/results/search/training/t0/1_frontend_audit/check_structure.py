"""T0.1 front-end audit, CPU-only read-only check (no GPU): does search/problem.structure -- what
proto/ir_study/common/cases._layer calls to get a case's extracted graph -- run on the traced TorchTitan training
step (check_trace.py's trace, --compat probe), and what it finds (ops by phase, residents, repeated-structure runs)."""
import argparse
import collections
import json
import os
import sys
import time
import traceback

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
    from autokernel.search.problem import structure
    from autokernel.workloads.registry import workload
    g0, kw = workload(dict(kind="torch", model="llama_train", flavor=a.flavor, L=a.layers, seq=a.seq, mesh=[8]))
    rec = dict(argv=sys.argv, traced_ops=len(g0.ops))
    t0 = time.time()
    try:
        st = structure(g0, kw["input_layouts"], kw["output_layouts"])
        g = st.g
        rec.update(seconds=time.time() - t0, ops=len(g.ops), by_phase=dict(collections.Counter(o.phase for o in g.ops)),
                   residents=dict(g.extraction.residents), outputs=list(g.outputs), clusters=st.clusters is not None,
                   runs=[dict(count=r.count, period=r.period, start=r.start) for r in
                         (st.fold.runs if st.fold is not None else ())],
                   notes=list(st.notes)[:20], windows=len(st.windows))
    except Exception:                           # noqa: BLE001 -- recorded
        rec.update(seconds=time.time() - t0, error=traceback.format_exc())
    json.dump(rec, open(a.out, "w"), indent=1, default=str)
    print(json.dumps(rec, indent=1, default=str)[:6000])


if __name__ == "__main__":
    main()
