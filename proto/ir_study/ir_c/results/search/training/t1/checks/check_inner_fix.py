"""T1 plan, CPU-only read-only PROBE: the effect of the proposed tracer change "a window's part axis is not flagged
INNER" (workloads/aten.py _Tracer.window, the (part, INNER) flag) on existing traced graphs.  --patch applies it
in-process (monkeypatch of _Tracer.window: the flags the original call appends for `part` are removed; nothing else);
without --patch the repository's tracer runs.  Modes:
  case NAME   proto/ir_study/common/cases.case(NAME, "full") -- C4 / C6 (full layers; C2 / C5 not touched): the traced
              graph's axes (size, flags, parts, sum_of) and ops, the extracted graph's axes and ops, per case op
              ir_c/space.splittable, and the attention ops' head roles; written as JSON for a diff of the two runs
  titan       the TorchTitan 70B one-layer step (t0 check_trace.py's trace, its --compat probe; titan_env): the attention
              ops' head roles and op_time (the INNER group axis of AUDIT_frontend.md section 3 (e))"""
import argparse
import json
import math
import os
import sys

os.environ["CUDA_VISIBLE_DEVICES"] = ""
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "t0", "1_frontend_audit"))


def patch():
    from autokernel.workloads import aten
    orig = aten._Tracer.window

    def window(self, n, v, x, part, offset):
        k = len(self.flags)
        y = orig(self, n, v, x, part, offset)
        if part is not None:
            self.flags[k:] = [(a, f) for a, f in self.flags[k:] if a is not part]
        return y
    aten._Tracer.window = window


def axes_of(g):
    return {a: [ax.size, sorted(ax.flags), list(ax.parts), list(ax.sum_of)] for a, ax in sorted(g.axes.items())}


def ops_of(g):
    return [[o.name, o.kind, o.phase, list(o.inputs), list(o.outputs), list(o.contract_axes), str(o.spec.get("fn"))]
            for o in g.ops]


def heads(g, names):
    from autokernel.mesh.ir import Tiling
    from autokernel.price.leaf import op_time
    from autokernel.price.machine import load
    from autokernel.runtime.dispatch import attention_roles, library_op
    m, tab = load("h100x8")
    out = []
    for n in names:
        o = g.op_by_name(n)
        if o.kind not in ("attention", "attention_bwd"):
            continue
        lop = library_op(g, o)
        _, batch, head, seq, inner = attention_roles(g, lop, lop.inputs[0])
        size = lambda axes: math.prod(g.axes[a].size for a in axes)          # noqa: E731
        try:
            t = op_time(g, o, Tiling("mesh", o.name, ()), m, tab) * 1e6
        except Exception as e:              # noqa: BLE001
            t = f"{type(e).__name__}: {e}"
        out.append(dict(op=n, kind=o.kind, batch=[batch, size(batch)], head=[head, size(head)],
                        inner=[inner, size(inner)], op_time_us=t))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=("case", "titan"))
    ap.add_argument("--name")
    ap.add_argument("--patch", action="store_true")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    if a.patch:
        patch()
    rec = dict(argv=sys.argv)
    if a.mode == "case":
        from proto.ir_study.common.cases import case
        from proto.ir_study.ir_c.space import splittable
        cs = case(a.name, "full")
        rec.update(traced_axes=axes_of(cs.traced), traced_ops=ops_of(cs.traced), axes=axes_of(cs.g), ops=ops_of(cs.g),
                   case_ops=list(cs.ops),
                   splittable={n: splittable(cs.g, cs.g.op_by_name(n)) for n in cs.ops},
                   heads=heads(cs.g, cs.ops))
    else:
        from check_trace import compat_model_config
        compat_model_config()
        from autokernel.workloads.registry import workload
        g, _ = workload(dict(kind="torch", model="llama_train", flavor="70B", L=1, seq=8192, mesh=[8]))
        rec.update(heads=heads(g, [o.name for o in g.ops]),
                   group_axis={a: [g.axes[a].size, sorted(g.axes[a].flags)] for a in ("wo_weight110",) if a in g.axes})
    json.dump(rec, open(a.out, "w"), indent=1, default=str)
    print(json.dumps({k: rec[k] for k in ("heads",) if k in rec}, indent=1, default=str)[:4000])
    if "group_axis" in rec:
        print("group axis:", rec["group_axis"])


if __name__ == "__main__":
    main()
