"""T1 plan, CPU-only read-only PROBE of the role-based alternative to the window-part INNER fix: the library operand
roles (runtime/dispatch.attention_roles) take as `inner` only the INNER axes of the score's contracted head dimension
(INNER axes the query shares with the key) and of the value width (INNER axes of the value operand), instead of every
INNER axis of the operand; with GQA the query's own axes are the head group whatever their flags (_query_head_group
drops its INNER filter on the axes no K / V operand carries).  Applied in-process (monkeypatch of the two functions
and of the module-level imports of attention_roles); the tracer is the repository's.  Modes as check_inner_fix.py
(`case NAME` for C4 / C6, `titan` for the TorchTitan 70B one-layer step); writes the attention ops' roles and op_time."""
import argparse
import json
import os
import sys

os.environ["CUDA_VISIBLE_DEVICES"] = ""
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "t0", "1_frontend_audit"))


def patch():
    from autokernel.runtime import dispatch as D

    def inner_set(g, op):
        q, k = D._attention_axes(g, op, op.inputs[0]), D._attention_axes(g, op, op.inputs[1])
        v = D._attention_axes(g, op, op.inputs[2])
        return {a for a in q if a in k and g.axes[a].has("inner")} | {a for a in v if g.axes[a].has("inner")}

    def attention_roles(g, op, t):
        axes = D._attention_axes(g, op, t)
        seq = [a for a in axes if a in (op.spec.get("query_axis", "s"), op.spec.get("key_axis", "k"))]
        ins = inner_set(g, op)
        inner = [a for a in axes if a in ins]
        hp = _query_head_group(g, op)
        if op.spec.get("gqa") and len(op.spec.get("score_parts", ())) == 1 and op.inputs[1] == op.inputs[2]:
            key_axes = D._attention_axes(g, op, op.inputs[1])
            hp = tuple(a for a in hp if a not in key_axes)
        head = [a for a in axes if a in hp]
        batch = [a for a in axes if a not in seq + inner + head]
        return axes, batch, head, seq, inner

    def _query_head_group(g, op):
        seq = (op.spec.get("query_axis", "s"), op.spec.get("key_axis", "k"))
        q, k = D._attention_axes(g, op, op.inputs[0]), D._attention_axes(g, op, op.inputs[1])
        if not op.spec.get("gqa"):
            shared = [a for a in q if a in k and a not in seq and not g.axes[a].has("inner")]
            return tuple(shared[1:])
        group = [a for a in q if a not in k and a not in seq]            # (was: and not g.axes[a].has("inner"))
        ren = op.spec.get("rename", {}).get(op.inputs[0], {})
        heads = set(group)
        for ta in g.tensors[op.inputs[0]].axes:
            leaves = [ren.get(p, p) for p in (g.axes[ta].parts or (ta,))]
            if set(leaves) & set(group):
                heads |= {a for a in leaves if a in k and not g.axes[a].has("inner")}
        return tuple(a for a in q if a in heads)

    D.attention_roles, D._query_head_group = attention_roles, _query_head_group
    import autokernel.price.leaf  # noqa: F401
    for mod in ("proto.ir_study.common.cost", "autokernel.price.leaf", "autokernel.runtime.lib"):
        m = __import__(mod, fromlist=["x"])
        if hasattr(m, "attention_roles"):
            m.attention_roles = attention_roles


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=("case", "titan"))
    ap.add_argument("--name")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    patch()
    from check_inner_fix import heads
    rec = dict(argv=sys.argv)
    if a.mode == "case":
        from proto.ir_study.common.cases import case
        cs = case(a.name, "full")
        rec["heads"] = heads(cs.g, cs.ops)
    else:
        from check_trace import compat_model_config
        compat_model_config()
        from autokernel.workloads.registry import workload
        g, _ = workload(dict(kind="torch", model="llama_train", flavor="70B", L=1, seq=8192, mesh=[8]))
        rec["heads"] = heads(g, [o.name for o in g.ops])
    json.dump(rec, open(a.out, "w"), indent=1, default=str)
    print(json.dumps(rec["heads"], indent=1, default=str)[:4000])


if __name__ == "__main__":
    main()
