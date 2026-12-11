"""T0.1 front-end audit, CPU-only read-only check (no GPU: CUDA_VISIBLE_DEVICES="").

Traces the registry's existing training workload (workloads/registry.workload, model "llama_train": TorchTitan Llama3,
forward + AOTAutograd backward + Adam, workloads/titan_train.build) at a given flavor / layer count / sequence length and
reports, from the traced graph only:
  - op counts by (phase, kind, fn); every op with more than one output
  - every attention / attention_bwd op: inputs, outputs, per-output contract axes (Op.out_contract), spec flags
  - the backward einsums of the first layer (dX / dW structure), the backward elementwise / rowwise fns
  - Graph.saved (bwd op -> forward tensors it reads): count and bytes of the distinct saved tensors
  - library classification (runtime/dispatch.library_op) and the replicated whole-op price (price/leaf.op_time on the
    h100x8 tables) of every op: which ops have no library match / no price
  - optionally the e-graph extraction (mesh/extract.expand): its op count and g.extraction.residents
Nothing is modified; the trace is the repository's own code path."""
import argparse
import collections
import json
import os
import sys
import time
import traceback

os.environ["CUDA_VISIBLE_DEVICES"] = ""


def tensor_bytes(g, t):
    import math
    return g.tensors[t].esize * math.prod(g.axes[a].size for a in g.tensors[t].axes)


def summarize(g):
    out = {}
    out["ops"] = len(g.ops)
    out["by_phase"] = dict(collections.Counter(o.phase for o in g.ops))
    out["by_phase_kind_fn"] = sorted([list(k) + [v] for k, v in collections.Counter(
        (o.phase, o.kind, str(o.spec.get("fn"))) for o in g.ops).items()])
    out["multi_output_ops"] = sorted(collections.Counter((o.phase, o.kind, str(o.spec.get("fn")), len(o.outputs))
                                                         for o in g.ops if len(o.outputs) > 1).items())
    att = []
    for o in g.ops:
        if o.kind in ("attention", "attention_bwd"):
            att.append(dict(name=o.name, kind=o.kind, phase=o.phase, inputs=list(o.inputs), outputs=list(o.outputs),
                            out_axes={t: list(g.tensors[t].axes) for t in o.outputs},
                            out_contract={t: list(o.out_contract(t)) for t in o.outputs},
                            contract_axes=list(o.contract_axes),
                            spec={k: o.spec[k] for k in ("causal", "gqa", "query_axis", "key_axis", "scale")
                                  if k in o.spec}))
    out["attention_ops"] = att
    # first-layer backward einsums: the bwd einsums whose operands include a first-layer parameter or its gradient
    bwd_einsum = [o for o in g.ops if o.phase == "bwd" and o.kind == "einsum"]
    out["bwd_einsum_count"] = len(bwd_einsum)
    out["bwd_einsum_sample"] = [dict(name=o.name, inputs={t: list(g.tensors[t].axes) for t in o.inputs},
                                     outputs={t: list(g.tensors[t].axes) for t in o.outputs},
                                     contract=list(o.contract_axes), fn=o.spec.get("fn"))
                                for o in bwd_einsum[:40]]
    out["bwd_elementwise_fns"] = dict(collections.Counter(str(o.spec.get("fn")) for o in g.ops
                                                          if o.phase == "bwd" and o.kind == "elementwise"))
    out["bwd_rowwise_fns"] = dict(collections.Counter(str(o.spec.get("fn")) for o in g.ops
                                                      if o.phase == "bwd" and o.kind == "rowwise"))
    saved = sorted({t for ts in g.saved.values() for t in ts})
    out["saved"] = dict(bwd_ops_with_saved=sum(1 for ts in g.saved.values() if ts), distinct_tensors=len(saved),
                        param_tensors=sum(1 for t in saved if t in g.params or g.tensors[t].role == "param"),
                        act_bytes=sum(tensor_bytes(g, t) for t in saved
                                      if not (t in g.params or g.tensors[t].role == "param")))
    out["params"] = len(g.params)
    out["grad_role_tensors"] = sum(1 for t in g.tensors.values() if t.role == "grad")
    out["opt_ops"] = sum(1 for o in g.ops if o.phase == "opt")
    out["inputs"], out["outputs"] = list(g.inputs), list(g.outputs)
    out["numerics_version"] = g.numerics_version
    return out


def library_and_price(g):
    """per op: runtime/dispatch.library_op (classify) and price/leaf.op_time replicated on the h100x8 tables"""
    from autokernel.mesh.ir import Tiling
    from autokernel.price.leaf import op_time
    from autokernel.price.machine import load
    from autokernel.runtime.dispatch import library_op
    m, tab = load("h100x8")
    nomatch, noprice, priced = collections.Counter(), collections.Counter(), collections.Counter()
    samples = {}
    for o in g.ops:
        key = f"{o.phase}|{o.kind}|{o.spec.get('fn')}"
        try:
            library_op(g, o)
        except Exception as e:                  # noqa: BLE001 -- recorded, not hidden
            nomatch[key] += 1
            samples.setdefault("nomatch:" + key, f"{o.name}: {type(e).__name__}: {e}"[:300])
            continue
        try:
            t = op_time(g, o, Tiling("mesh", o.name, ()), m, tab)
            priced[key] += 1
            samples.setdefault("price:" + key, f"{o.name}: {t * 1e6:.1f} us")
        except Exception as e:                  # noqa: BLE001
            noprice[key] += 1
            samples.setdefault("noprice:" + key, f"{o.name}: {type(e).__name__}: {e}"[:300])
    return dict(nomatch=dict(nomatch), noprice=dict(noprice), priced=dict(priced), samples=samples)


def compat_model_config():
    """PROBE ONLY (not a repository change): titan_train.model_config with its one TorchTitan-API line adapted to the
    TorchTitan checkout on the box (9b8c73318), where Decoder.Config has `local_compile: LocalCompileConfig` instead of
    `local_compile_regions` (titan_train.py:61 raises AttributeError there).  GraphTrainer's own
    configs.to_graph_trainer_config does `graph_model.local_compile = LocalCompileConfig()` (no regions); every other
    line is titan_train.model_config's."""
    from autokernel.workloads import titan_train

    def model_config(flavor, seq, layers=None, *, parallelism=None, attn_backend="varlen", traced=True):
        from torchtitan.config.parallelism import ParallelismConfig
        from torchtitan.distributed.local_compile import LocalCompileConfig
        from torchtitan.experiments.graph_trainer.common_utils import disable_inplace_wgrad_accum
        from torchtitan.models.common.rope import CosSinRoPE
        from torchtitan.models.llama3.flavors import build_model_config
        cfg = build_model_config(flavor, parallelism=parallelism or ParallelismConfig(), seq_len=seq,
                                 attn_backend=attn_backend)
        if layers is not None:
            cfg.layers = cfg.layers[:layers]
        if traced:
            cfg.local_compile = LocalCompileConfig()          # was: cfg.local_compile_regions = []
            disable_inplace_wgrad_accum(cfg)
        for layer in cfg.layers:
            r = layer.attention.rope
            layer.attention.rope = CosSinRoPE.Config(dim=r.dim, max_context_length=r.max_context_length, theta=r.theta)
        return cfg
    titan_train.model_config = model_config

    # second drift: Decoder._get_attention_metadata(positions, *, padding_mask, max_num_documents) reads
    # max_context_length from self.config (set from seq_len above); titan_train._Step.forward passes it as a keyword
    import torch
    import torch.nn.functional as F

    def step_forward(self, tokens, labels):
        positions = torch.arange(tokens.shape[0])
        meta = self.model._get_attention_metadata(positions, max_num_documents=1)   # was: + max_context_length=T
        return F.cross_entropy(self.model(tokens, positions, meta).float(), labels)
    titan_train._Step.forward = step_forward


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--flavor", required=True)
    ap.add_argument("--layers", type=int, required=True)
    ap.add_argument("--seq", type=int, required=True)
    ap.add_argument("--extract", action="store_true", help="also run the e-graph extraction (mesh/extract.expand)")
    ap.add_argument("--compat", action="store_true", help="probe only: compat_model_config (see its docstring)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    import torch
    from autokernel.workloads.registry import workload
    if a.compat:
        compat_model_config()
    rec = dict(argv=sys.argv, torch=torch.__version__, python=sys.version.split()[0], executable=sys.executable)
    try:
        import torchtitan
        rec["torchtitan_path"] = list(torchtitan.__path__)
    except ImportError as e:
        rec["torchtitan_path"] = repr(e)
    d = dict(kind="torch", model="llama_train", flavor=a.flavor, L=a.layers, seq=a.seq, mesh=[8])
    rec["workload"] = d
    t0 = time.time()
    try:
        g, kw = workload(d)
    except Exception as e:                      # noqa: BLE001
        rec["trace_error"] = traceback.format_exc()
        json.dump(rec, open(a.out, "w"), indent=1)
        print(rec["trace_error"])
        raise SystemExit(1) from e
    rec["trace_seconds"] = time.time() - t0
    rec["output_layouts"] = {t: str(lay) for t, lay in kw["output_layouts"].items()}
    rec["traced"] = summarize(g)
    t0 = time.time()
    rec["traced_library"] = library_and_price(g)
    rec["traced_library_seconds"] = time.time() - t0
    if a.extract:
        from autokernel.mesh.extract import expand
        t0 = time.time()
        try:
            ge = expand(g)
            rec["extract_seconds"] = time.time() - t0
            rec["extracted"] = dict(ops=len(ge.ops), by_phase=dict(collections.Counter(o.phase for o in ge.ops)),
                                    residents=dict(ge.extraction.residents),
                                    classes=len(ge.extraction.sources),
                                    counts=list(getattr(ge, "_extraction_counts", ())))
        except Exception:                       # noqa: BLE001
            rec["extract_error"] = traceback.format_exc()
    json.dump(rec, open(a.out, "w"), indent=1, default=str)
    print(json.dumps({k: v for k, v in rec.items() if k not in ("traced",)}, indent=1, default=str)[:6000])
    print(json.dumps(rec["traced"]["by_phase_kind_fn"]))


if __name__ == "__main__":
    main()
