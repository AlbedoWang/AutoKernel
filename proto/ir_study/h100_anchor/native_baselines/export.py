"""P3 weight exporter: the harness's seeded single-layer weights and input activation of a case at a sequence length,
in Hugging Face names, with our single-GPU fp32 reference output, for the native baselines (ulysses.py, titan.py).

What is exported (one torch.save file per case and S):
  trace     the layer as common/cases.py traces it (workloads/registry.workload, the same model, batch, mesh and
            "ends": {}; config = cases.CONFIGS[model]["full"] with max_position_embeddings = S, so S = 32768 is
            exactly the case execute.py runs)
  values    runtime/harness.seeded_values(trace, seed=0), the function execute.py calls: X0 and every weight as drawn.
            cos / sin are the exception: seeded_values draws them standard normal like any input, which is not a
            rotation (independent halves) and which no native module can take (TorchTitan builds its RoPE table from
            positions); they are replaced by the rotary tables of the upstream module the tracer calls
            (rotary_emb over positions 0..S-1, fp32), the values the traced layer is called with in the model
  ref       runtime/lib.reference(trace, values, fp32) at the layer output (our single-GPU fp32 reference); also the
            bf16 reference's distance to it, as execute.py prints
  hf        the weights under the decoder layer's own parameter names (a traced weight the tracer split along its
            output rows -- name + "s0", "s1", ... -- concatenated back in that order), each checked equal in shape
            to the module's parameter
  config    the Hugging Face config of the trace (to_dict), from which the native scripts build their modules
  cos, sin  the rotary tables above (fp32 [S, d]): execute.py --rotary takes them, so our plans run on these inputs
Self-check: the upstream decoder layer built from `config`, loaded with `hf`, called as the tracer calls it
(llama_torch._Layer) in fp32 on one GPU with X0 and the tables; its distance to `ref` is printed and saved.
usage: python -m proto.ir_study.h100_anchor.native_baselines.export OUT.pt --case {C4,C6,C7} --seq S
       (ak_env; unset LD_LIBRARY_PATH; PYTHONHASHSEED=0)"""
import argparse
import time

import torch

from autokernel.runtime import harness, lib
from autokernel.workloads import deepseek_torch, llama_torch
from autokernel.workloads.registry import workload
from proto.ir_study.common.cases import BATCH, CASES, CONFIGS, WORLD, full_layer_gate
from proto.ir_study.h100_anchor.native_baselines.gate import rel_error


def hf_module(model, config):
    """(the upstream config, the model with one layer) as workloads/{llama,deepseek}_torch.build_layer construct them"""
    if model == "llama_prefill":
        from transformers import LlamaConfig, LlamaModel
        cfg = LlamaConfig(**dict(llama_torch.CONFIG, **config, num_hidden_layers=1))
        cfg._attn_implementation = "sdpa"
        return cfg, LlamaModel(cfg)
    from transformers import DeepseekV3Config, DeepseekV3Model
    cfg = DeepseekV3Config(**dict(deepseek_torch.CONFIG, **config, num_hidden_layers=1, first_k_dense_replace=1))
    cfg._attn_implementation = "sdpa"
    return cfg, DeepseekV3Model(cfg)


def hf_state(layer, params, values):
    """the layer's parameters from the traced weights: name -> traced 'layer_' + name with '.' -> '_', or its row
    splits 'layer_..._weights0', '...s1', ... concatenated along dim 0"""
    out, used = {}, set()
    for name, p in layer.named_parameters():
        key = "layer_" + name.replace(".", "_")
        if key in params:
            parts = [key]
        else:
            parts = sorted((k for k in params if k.startswith(key + "s") and k[len(key) + 1:].isdigit()),
                           key=lambda k: int(k[len(key) + 1:]))
        if not parts:
            raise KeyError(f"{name}: no traced weight {key} or {key}s<i>")
        w = torch.cat([values[k] for k in parts], dim=0)
        if tuple(w.shape) != tuple(p.shape):
            raise ValueError(f"{name}: traced {parts} give {tuple(w.shape)}, the module has {tuple(p.shape)}")
        out[name] = w
        used.update(parts)
    if used != set(params):
        raise ValueError(f"traced weights not mapped: {sorted(set(params) - used)}")
    return out


def _export_decode(out, name, seq, model, g0, values, cfg, hf, t0):
    x = values["X0"].reshape(BATCH[model], 1, -1)
    decode = deepseek_torch._Decode(hf.layers[0], cfg, seq).cuda().eval()
    assert torch.equal(decode.positions.cpu(), values["const0"])
    cos, sin = hf.rotary_emb(x.float().cuda(), decode.positions.view(1, 1))
    values["cos"], values["sin"] = (v.reshape_as(values[t]).cpu() for t, v in (("cos", cos), ("sin", sin)))
    params = set(g0.params) - set(g0.meta["torch"]["consts"])
    state = hf_state(hf.layers[0], params, values)
    hf.layers[0].load_state_dict(state, strict=True)
    print(name, "positions", decode.positions, "traced + seeded", time.time()-t0, flush=True)
    refs = {}
    for dtype in (torch.float32, torch.bfloat16):
        outputs = lib.reference(g0, values, dtype=dtype)
        refs[dtype] = {t: outputs[t].float().cpu() for t in g0.outputs}
        del outputs
    ref = refs[torch.float32]
    ys = decode(x.cuda(), cos, sin, *(values[t].cuda().unsqueeze(1) for t in ("Kcbefore_0", "Vcbefore_0")))
    for t, y in zip(g0.outputs, ys, strict=True):
        for key, got in (("hf_fp32", y.reshape_as(ref[t]).cpu()), ("bf16", refs[torch.bfloat16][t])):
            err = rel_error(got, ref[t])
            slot = rel_error(got[:, -1], ref[t][:, -1]) if got.ndim == 3 else err
            print(t, list(got.shape), key, err, "last", slot, flush=True)
            assert err <= 0.025 and slot <= 0.025
    torch.save(dict(case=name, model=model, seq=seq, seed=0, config=cfg.to_dict(), hf=state,
                    x=values["X0"], cos=values["cos"], sin=values["sin"], ref=ref["X1"], refs=ref), out)

def main(out, name, seq):
    torch.set_grad_enabled(False)
    model, part = CASES[name]
    if part != "whole":
        raise SystemExit(f"{name}: P3 exports full layers only (C4, C6, C7)")
    config = dict(CONFIGS[model]["full"], max_position_embeddings=seq)
    t0 = time.time()
    g0, _ = workload(dict(kind="torch", model=model, L=1, batch=BATCH[model], mesh=[WORLD], ends={}, config=config))
    values = harness.seeded_values(g0, seed=0)
    cfg, hf = hf_module(model, config)
    hf = hf.float().cuda().eval()
    if model == "deepseek_v3_decode":
        return _export_decode(out, name, seq, model, g0, values, cfg, hf, t0)
    x = values["X0"].reshape(BATCH[model], seq, -1)
    cos, sin = hf.rotary_emb(x.float().cuda(), torch.arange(seq, device="cuda").unsqueeze(0))
    for t, v in (("cos", cos), ("sin", sin)):
        if tuple(values[t].shape) != tuple(v.shape[1:]):
            raise ValueError(f"{t}: traced {tuple(values[t].shape)}, rotary table {tuple(v.shape)}")
        values[t] = v[0].cpu()
    (out_name,) = g0.outputs
    print(f"{name} S={seq}: traced + seeded in {time.time() - t0:.1f} s", flush=True)
    t0 = time.time()
    r32 = lib.reference(g0, values, dtype=torch.float32)
    ref = r32[out_name].float().cpu()
    del r32
    r16 = lib.reference(g0, values, dtype=torch.bfloat16)
    ref16 = r16[out_name].float().cpu()
    del r16
    torch.cuda.empty_cache()
    e16 = rel_error(ref16, ref)
    print(f"reference {time.time() - t0:.1f} s; bf16 reference vs fp32 reference: {e16:.3e}", flush=True)
    layer = hf.layers[0]
    state = hf_state(layer, g0.params, values)
    layer.load_state_dict({k: v.float() for k, v in state.items()}, strict=True)
    y = llama_torch._Layer(layer, cfg)(x.float().cuda(), cos, sin)
    e_hf = rel_error(y.reshape(ref.shape).cpu(), ref)
    print(f"self-check: upstream layer fp32 (1 GPU) vs fp32 reference: {e_hf:.3e}", flush=True)
    torch.save(dict(case=name, model=model, seq=seq, seed=0, config=cfg.to_dict(), hf={k: v.contiguous() for k, v in
                    state.items()}, x=values["X0"].contiguous(), cos=values["cos"].contiguous(),
                    sin=values["sin"].contiguous(), ref=ref, bf16_ref_err=e16, selfcheck_err=e_hf,
                    traced_params=list(g0.params)), out)
    print(f"saved {out}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--case", required=True)
    ap.add_argument("--seq", type=int, required=True)
    a = ap.parse_args()
    main(a.out, full_layer_gate(a.case), a.seq)
