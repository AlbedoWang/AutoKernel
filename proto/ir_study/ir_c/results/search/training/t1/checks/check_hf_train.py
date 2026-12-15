"""T1 plan, CPU-only read-only PROBE (no GPU: CUDA_VISIBLE_DEVICES="").  Not a repository change.

Traces one Hugging Face Llama decoder layer forward + backward with the repository's tracer (workloads/aten.trace,
joint_loss), built exactly as workloads/llama_torch.build_layer builds C4's layer (LlamaModel(num_hidden_layers=1),
sdpa, bf16, the rotary tables from model.rotary_emb, llama_torch._Layer, names X0 / cos / sin), except:
  - the graph is traced outside torch.no_grad() (build_layer traces inside it, which would leave no backward);
  - the module returns the scalar sum over every dimension of X1 * dX1 with dX1 an input of X1's shape (the vector-Jacobian seed: its
    gradient with respect to X1 is dX1, so the backward is the layer's backward for an incoming gradient dX1);
  - X0 requires grad, so the joint graph also returns dX0.
--ac: the layer call wrapped in torch.utils.checkpoint(..., use_reentrant=False) (option A of the T1 plan).
--config 70b: Meta-Llama-3-70B's widths over llama_torch.CONFIG (hidden 8192, intermediate 28672, heads 64 / 8);
         8b: llama_torch.CONFIG as is (C4's).  --seq: the context (max_position_embeddings).
Reports: the joint program's output specs, the graph's ops by phase / kind / fn, multi-output ops, outputs, the head
roles of every attention / attention_bwd op (runtime/dispatch.attention_roles) and the INNER flags of the query
leaves, library match + replicated op_time of every op (h100x8), recompute evidence (forward-kind ops in phase bwd),
and the e-graph extraction's residents: as traced (opt ops present), with the opt ops removed (their gradients made
graph outputs instead), and with the opt ops removed under the probe rule R1 (is_static: no parameter is static in a
graph that has a bwd-phase op)."""
import argparse
import collections
import copy
import json
import math
import os
import sys
import time
import traceback

os.environ["CUDA_VISIBLE_DEVICES"] = ""
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "t0", "1_frontend_audit"))

L70B = dict(hidden_size=8192, intermediate_size=28672, num_attention_heads=64, num_key_value_heads=8)


def heads_of(g, o):
    from autokernel.runtime.dispatch import attention_roles, library_op
    lop = library_op(g, o)
    _, batch, head, seq, inner = attention_roles(g, lop, lop.inputs[0])
    size = lambda axes: math.prod(g.axes[a].size for a in axes)          # noqa: E731
    q_leaves = [x for ax in g.tensors[o.inputs[0]].axes for x in g.leaf_axes(ax)]
    return dict(op=o.name, kind=o.kind, phase=o.phase, batch=batch, head=head, seq=seq, inner=inner,
                heads_role=size(head), batch_role=size(batch), inner_width=size(inner),
                q_leaf_flags={x: [g.axes[x].size, sorted(g.axes[x].flags)] for x in q_leaves})


def residents(g, rule):
    from autokernel.mesh import egraph, saturate
    from autokernel.mesh.extract import expand
    orig = egraph.is_static
    if rule == "R1":
        def is_static(gg, root):
            if any(o.phase == "bwd" for o in gg.ops):
                from autokernel.kernel.expr import Tensor, walk
                if any(isinstance(n, Tensor) and n.name in gg.params and gg.tensors[n.name].role == "param"
                       for n in walk(root)):
                    return False
            return orig(gg, root)
        egraph.is_static = saturate.is_static = is_static
    try:
        ge = expand(g)
        sig = sorted(collections.Counter(f"{o.phase}|{o.kind}|{o.spec.get('fn')}" for o in ge.ops).items())
        return dict(ops=len(ge.ops), residents=dict(ge.extraction.residents), op_signature=sig,
                    definitions={r: str(ge.definitions.get(r))[:400] for r in ge.extraction.residents.values()},
                    resident_readers={r: [o.name for o in ge.ops if r in o.inputs]
                                      for r in ge.extraction.residents.values()})
    except Exception:                       # noqa: BLE001
        return dict(error=traceback.format_exc()[-2000:])
    finally:
        egraph.is_static = saturate.is_static = orig


def strip_opt(g):
    """a copy of g without its opt ops; each opt op's gradient input becomes a graph output"""
    h = copy.copy(g)
    h.ops = [o for o in g.ops if o.phase != "opt"]
    h._prod = {t: o for o in h.ops for t in o.outputs}
    grads = [o.inputs[1] for o in g.ops if o.phase == "opt"]
    h.outputs = list(g.outputs) + [t for t in grads if t not in g.outputs]
    return h


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", choices=("70b", "8b"), required=True)
    ap.add_argument("--seq", type=int, required=True)
    ap.add_argument("--ac", action="store_true")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    import torch
    from torch import nn
    from transformers import LlamaConfig, LlamaModel

    from autokernel.workloads import llama_torch
    from autokernel.workloads.aten import _joint, trace
    from check_trace import library_and_price, summarize

    config = dict(llama_torch.CONFIG, max_position_embeddings=a.seq, **(L70B if a.config == "70b" else {}))
    cfg = LlamaConfig(**dict(config, num_hidden_layers=1))
    cfg._attn_implementation = "sdpa"

    class _Train(nn.Module):
        def __init__(self, layer, config, ac):
            super().__init__()
            self.inner, self.ac = llama_torch._Layer(layer, config), ac

        def forward(self, x, cos, sin, dy):
            if self.ac:
                y = torch.utils.checkpoint.checkpoint(self.inner, x, cos, sin, use_reentrant=False)
            else:
                y = self.inner(x, cos, sin)
            return (y * dy).sum(dim=(0, 1, 2))      # (aten.trace: a sum over listed dimensions)

    rec = dict(argv=sys.argv, torch=torch.__version__, config=config)
    with torch.device("cpu"), torch.no_grad():
        model = LlamaModel(cfg).bfloat16()
        x = torch.empty((1, a.seq, cfg.hidden_size), dtype=torch.bfloat16)
        cos, sin = model.rotary_emb(x, torch.arange(a.seq).unsqueeze(0))
    x = x.normal_().requires_grad_(True)
    dy = torch.empty_like(x).detach()
    mod = _Train(model.layers[0], cfg, a.ac)
    args = (x, cos, sin, dy)
    t0 = time.time()
    try:
        ep = _joint(torch.export.export(mod, args, strict=False), 0)
        rec["output_specs"] = [(str(s.kind).split(".")[-1], s.arg.name, getattr(s, "target", None))
                               for s in ep.graph_signature.output_specs]
        rec["export_seconds"] = time.time() - t0
        n_out = len(ep.graph_signature.output_specs)
        user_grad = [i for i, s in enumerate(ep.graph_signature.output_specs)
                     if "USER_INPUT" in str(s.kind)]
        names = {0: "loss", **{i: "dX0" for i in user_grad[:1]}}
        g = trace(mod, args, names={0: ("b", "s", "e"), 3: ("b", "s", "e")},
                  input_names={0: "X0", 1: "cos", 2: "sin", 3: "dX1"}, output_names=names,
                  mesh=(("u", 8),), preserve_float_casts=True, name="llama_layer_train_probe", joint_loss=0)
    except Exception:                       # noqa: BLE001
        rec["trace_error"] = traceback.format_exc()[-5000:]
        rec["trace_seconds"] = time.time() - t0
        json.dump(rec, open(a.out, "w"), indent=1, default=str)
        print(json.dumps(rec, indent=1, default=str)[-6000:])
        raise SystemExit(1)
    rec["trace_seconds"] = time.time() - t0
    rec["n_output_specs"] = n_out
    rec["traced"] = summarize(g)
    rec["outputs"] = {t: [list(g.tensors[t].axes), g.tensors[t].role] for t in g.outputs}
    rec["attention_heads"] = [heads_of(g, o) for o in g.ops if o.kind in ("attention", "attention_bwd")]
    rec["recompute_evidence"] = dict(collections.Counter(
        f"{o.kind}|{o.spec.get('fn')}" for o in g.ops if o.phase == "bwd" and o.kind in ("attention", "einsum")))
    rec["traced_library"] = library_and_price(g)
    rec["residents_traced"] = residents(g, "current")
    h = strip_opt(g)
    rec["residents_opt_stripped_current_rule"] = residents(h, "current")
    rec["residents_opt_stripped_rule_R1"] = residents(h, "R1")
    json.dump(rec, open(a.out, "w"), indent=1, default=str)
    show = {k: v for k, v in rec.items() if k not in ("traced", "traced_library")}
    print(json.dumps(show, indent=1, default=str)[:9000])
    print(json.dumps(rec["traced"]["by_phase_kind_fn"]))
    print("nomatch", rec["traced_library"]["nomatch"], "noprice", rec["traced_library"]["noprice"])


if __name__ == "__main__":
    main()
