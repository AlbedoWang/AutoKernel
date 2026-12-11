"""T0.1 front-end audit, CPU-only read-only PROBE (no GPU: CUDA_VISIBLE_DEVICES="").

The registry has no DeepSeek-V3 training workload (registry.py: deepseek_v3_* are traced one layer alone, forward only).
This probe asks only whether the existing tracer (workloads/aten.trace, joint_loss) covers the backward of DeepSeek-V3's
layer 0 at full width: Hugging Face DeepseekV3ForCausalLM with num_hidden_layers=1 (layer 0, dense MLP through
first_k_dense_replace=1), deepseek_torch.CONFIG's dimensions (rope_interleave False, sdpa), the model's own causal-LM
loss (its loss_function with shift_labels given, so no label padding is traced), tokens [1, seq].  Not a workload: its
batch / sequence length are not a T1 decision.  Reports the same summaries as check_trace.py."""
import argparse
import json
import os
import sys
import time
import traceback

os.environ["CUDA_VISIBLE_DEVICES"] = ""
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seq", type=int, required=True)
    ap.add_argument("--small", action="store_true", help="cases.py's small MLA widths instead of the full ones")
    ap.add_argument("--extract", action="store_true")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    import torch
    from torch import nn
    from transformers import DeepseekV3Config, DeepseekV3ForCausalLM

    from autokernel.workloads import deepseek_torch
    from autokernel.workloads.aten import trace
    from check_trace import library_and_price, summarize

    config = dict(deepseek_torch.CONFIG, max_position_embeddings=a.seq)
    if a.small:
        from proto.ir_study.common.cases import _MLA
        config.update(_MLA)
    cfg = DeepseekV3Config(**dict(config, num_hidden_layers=1, first_k_dense_replace=1))
    cfg._attn_implementation = "sdpa"
    with torch.device("cpu"), torch.no_grad():
        model = DeepseekV3ForCausalLM(cfg).bfloat16()

    class _Step(nn.Module):
        def __init__(self, lm):
            super().__init__()
            self.lm = lm

        def forward(self, ids, labels):
            return self.lm(input_ids=ids, labels=labels, shift_labels=labels, use_cache=False).loss

    rec = dict(argv=sys.argv, torch=torch.__version__, config=config)
    ids = torch.zeros((1, a.seq), dtype=torch.int64)
    t0 = time.time()
    try:
        g = trace(_Step(model), (ids, ids.clone()), mesh=(("u", 8),), name="deepseek_v3_l0_train_probe",
                  preserve_float_casts=True, numerics_version=2, names={0: ("b", "s"), 1: ("b", "s")},
                  input_names={0: "tok", 1: "labels"}, output_names={0: "loss"},
                  int_ranges={0: cfg.vocab_size, 1: cfg.vocab_size}, joint_loss=0)
    except Exception:                           # noqa: BLE001 -- recorded
        rec["trace_error"] = traceback.format_exc()
        rec["trace_seconds"] = time.time() - t0
        json.dump(rec, open(a.out, "w"), indent=1, default=str)
        print(rec["trace_error"][-4000:])
        raise SystemExit(1)
    rec["trace_seconds"] = time.time() - t0
    rec["traced"] = summarize(g)
    rec["traced_library"] = library_and_price(g)
    if a.extract:
        from autokernel.mesh.extract import expand
        t0 = time.time()
        try:
            ge = expand(g)
            rec["extracted"] = dict(ops=len(ge.ops), residents=dict(ge.extraction.residents),
                                    seconds=time.time() - t0)
        except Exception:                       # noqa: BLE001
            rec["extract_error"] = traceback.format_exc()
    json.dump(rec, open(a.out, "w"), indent=1, default=str)
    print(json.dumps({k: v for k, v in rec.items() if k != "traced"}, indent=1, default=str)[:5000])
    print(json.dumps(rec["traced"]["by_phase_kind_fn"]))


if __name__ == "__main__":
    main()
