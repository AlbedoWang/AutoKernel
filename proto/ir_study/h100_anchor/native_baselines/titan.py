"""P3 baselines: TorchTitan (main, ~/torchtitan) tensor parallel with sequence parallel, synchronous or async, on one
decoder layer -- C4: the Llama-3 8B flavor's block (torchtitan/models/llama3/flavors.py _8b); C6: the DeepSeek-V3
671B flavor's layer 0 (dense MLP + MLA, torchtitan/models/deepseek_v3/flavors.py _671b).  The numeric gate only.

Recipe (upstream entry points): the flavor's model config with its first layer only, built on meta under
ParallelismContext.activate_spmd and parallelized by BaseModel.parallelize (each module's sharding_config: wqkv / w13 /
wq_b / wkv_b column-parallel, wo / w2 row-parallel, the residual stream sequence-sharded over TP;
models/common/decoder_sharding.py, models/deepseek_v3/sharding.py) with ParallelismConfig(tensor_parallel_degree=8,
enable_sequence_parallel=True, data_parallel_shard_degree=1); async TP = config/transform/async_tensor_parallel.py
AsyncTensorParallelTransform (ColumnParallelLinear -> AsyncColumnParallelLinear: symm_mem fused_all_gather_matmul;
RowParallelLinear -> AsyncRowParallelLinear: fused_matmul_reduce_scatter).  torch.compile: the model's
local_compile regions (TorchTitan main compiles named regions, not whole blocks), less "loss" (the trainer's).
Fields set to the traced Hugging Face config (rule 1; printed with the table): RoPE without scaling at the HF
rope_theta (the flavors use Llama-3.1 / YaRN scaling), the context length S.
Weights: the export's HF-named layer weights through the model's own StateDictAdapter.from_hf (Llama: q / k rows
reverse-permuted to TorchTitan's interleaved RoPE pairs; fused wqkv / w13), each DTensor parameter given its
local block (compute_local_shape_and_global_offset).  C6 with rope_interleave False in the HF config: the rope rows
of q_b_proj and kv_a_proj_with_mqa are first put in the interleaved order the adapter's HF checkpoint convention has.
Attention (inner attention of the flavor's attn_backend):
  varlen_cudnn    VarlenInnerAttention with sdpa_backends ["CUDNN_ATTENTION"] (matched to execute.py)
  varlen_default  VarlenInnerAttention as the flavor builds it (priority CUDNN_ATTENTION, FLASH_ATTENTION; FA3
                  activated)
  flex            FlexInnerAttention (construction check only when FA3 is not installed; not a P3 backend)
Input: rank r holds tokens [r S/8, (r+1) S/8) of X0 as [S/8, D] (the residual stream's sequence-parallel layout),
positions 0..S-1 and the attention metadata the inner attention builds from them; forward under torch.inference_mode.
usage: torchrun --nproc_per_node=8 titan.py OUT.jsonl EXPORT.pt --mode {tp_sp,async_tp}
       --attn {varlen_cudnn,varlen_default,flex}   (titan_env; unset LD_LIBRARY_PATH; PYTHONPATH the repo)"""
import argparse
import dataclasses
import json
import os
import tempfile
import time

import torch
import torch.distributed as dist

from proto.ir_study.h100_anchor.native_baselines.gate import (gathered_error, graph_check, measure, profile,
                                                             profiled_names)


def model_config(ex, attn, par):
    """the flavor's config with its first layer, its RoPE and context set to the HF config's, the inner attention set
    by `attn`; (config, field table rows (field, HF, TorchTitan))"""
    hf, seq = ex["config"], ex["seq"]
    backend = "flex" if attn == "flex" else "varlen"
    if ex["model"] == "llama_prefill":
        from torchtitan.models.llama3 import flavors
        cfg = flavors.build_model_config("70B" if "layers" in ex else "8B", parallelism=par, seq_len=seq, attn_backend=backend)
    else:
        from torchtitan.models.deepseek_v3 import flavors
        # build_model_config caps the 671B flavor at 16384 tokens (MODEL_FLAVORS); the flavor function itself
        cfg = flavors._671b(backend, seq_len=seq, parallelism=par)
    cfg.layers = cfg.layers[:len(ex["layers"]) if "layers" in ex else 1]
    cfg.local_compile.regions = [r for r in cfg.local_compile.regions if r != "loss"]
    att = cfg.layers[0].attention
    theta = hf["rope_parameters"]["rope_theta"]
    if hf["rope_parameters"].get("rope_type", "default") != "default":
        raise SystemExit(f"HF rope_parameters {hf['rope_parameters']}: only the default RoPE is mapped")
    for layer in cfg.layers:
        layer.attention.rope = dataclasses.replace(layer.attention.rope, theta=theta, scaling=None, max_context_length=seq)
    inner = att.inner_attention
    inner = getattr(inner, "inner_attention", inner)     # MLA: MLAAttention.Config wraps the varlen / flex config
    if attn == "varlen_cudnn":
        inner.sdpa_backends = ["CUDNN_ATTENTION"]
    lay = cfg.layers[0]
    rows = [("hidden_size", hf["hidden_size"], cfg.dim),
            ("rms_norm_eps", hf["rms_norm_eps"], (lay.attention_norm.eps, lay.ffn_norm.eps)),
            ("intermediate_size", hf["intermediate_size"], lay.feed_forward.w2.in_features),
            ("num_attention_heads", hf["num_attention_heads"], att.n_heads),
            ("rope_theta", theta, att.rope.theta),
            ("rope_type / scaling", hf["rope_parameters"].get("rope_type", "default"), att.rope.scaling),
            ("max_position_embeddings / S", seq, att.rope.max_context_length)]
    if ex["model"] == "llama_prefill":
        rows += [("num_key_value_heads", hf["num_key_value_heads"], att.n_kv_heads),
                 ("head_dim", hf["hidden_size"] // hf["num_attention_heads"], att.rope.dim)]
    else:
        rows += [(k, hf[k], getattr(att, k)) for k in ("q_lora_rank", "kv_lora_rank", "qk_nope_head_dim",
                                                         "qk_rope_head_dim", "v_head_dim")]
        rows += [("q_a / kv_a norm eps", 1e-6, (att.q_norm.eps, att.kv_norm.eps)),
                 ("softmax scale", (hf["qk_nope_head_dim"] + hf["qk_rope_head_dim"]) ** -0.5, att.softmax_scale),
                 ("rope_interleave (HF; TorchTitan RoPE is complex pairs)", hf["rope_interleave"], "pairs")]
    return cfg, rows


def interleave_rope_rows(w, heads, rope):
    """rows [h, ..., rope] of an HF weight in rotate-half order -> interleaved pairs (2i, 2i+1) = (i, i + rope/2)"""
    w = w.reshape(heads, -1, w.shape[-1])
    head, tail = w[:, :-rope], w[:, -rope:]
    tail = tail.reshape(heads, 2, rope // 2, -1).transpose(1, 2).reshape(heads, rope, -1)
    return torch.cat([head, tail], dim=1).reshape(-1, w.shape[-1])


def load(model, cfg, ex):
    """the export's HF layer weights through the model's StateDictAdapter.from_hf into its (DTensor) parameters"""
    from torch.distributed.tensor import DTensor
    from torch.distributed.tensor._utils import compute_local_shape_and_global_offset
    layers = ex["layers"] if "layers" in ex else [ex["hf"]]
    hf = {f"model.layers.{j}.{k}": v for j, layer in enumerate(layers) for k, v in layer.items()}
    c = ex["config"]
    if ex["model"] != "llama_prefill" and not c["rope_interleave"]:
        for j in range(len(layers)):
            q = f"model.layers.{j}.self_attn.q_b_proj.weight"
            kv = f"model.layers.{j}.self_attn.kv_a_proj_with_mqa.weight"
            hf[q] = interleave_rope_rows(hf[q], c["num_attention_heads"], c["qk_rope_head_dim"])
            hf[kv] = interleave_rope_rows(hf[kv], 1, c["qk_rope_head_dim"])
    tt = type(model).state_dict_adapter_cls(cfg, None).from_hf(hf)
    params = dict(model.named_parameters())
    loaded = []
    with torch.no_grad():
        for k, full in tt.items():
            p = params[k]
            full = full.to(device="cuda", dtype=p.dtype)
            if tuple(full.shape) != tuple(p.shape):
                raise ValueError(f"{k}: adapter gives {tuple(full.shape)}, the model has {tuple(p.shape)}")
            if isinstance(p, DTensor):
                shape, off = compute_local_shape_and_global_offset(p.shape, p.device_mesh, p.placements)
                p.to_local().copy_(full[tuple(slice(o, o + n) for o, n in zip(off, shape))])
            else:
                p.copy_(full)
            loaded.append(k)
    missing = sorted(k for k in params if k.startswith("layers.") and k not in loaded)
    if missing:
        raise ValueError(f"layer parameters not loaded: {missing}")
    return loaded


def _training_stack(ex, cp, tp, async_tp, explicit, sync, contexts):
    """T0.4 native training stack without rematerialization."""
    from torchtitan.config.configs import CommConfig, PrecisionConfig
    from torchtitan.config.parallelism import ParallelismConfig
    from torchtitan.config.transform import ContextParallelTransform
    from torchtitan.distributed.parallelism_context import DistributedTopology, ParallelismContext
    from torchtitan.models.common.attention import VarlenInnerAttention
    from torchtitan.models.common.attention.cp_attention import UlyssesVarlenInnerAttention
    from torchtitan.tools import utils

    rank, world = dist.get_rank(), dist.get_world_size()
    seq = ex["seq"]
    par = ParallelismConfig(tensor_parallel_degree=tp, context_parallel_degree=cp,
                            data_parallel_shard_degree=1, enable_sequence_parallel=tp>1)
    par.storage_sharding.reshard_after_forward = "always"
    if (cp, tp) not in contexts:
        ctx = ParallelismContext.from_config(par, DistributedTopology(world_size=world),
                                             dump_folder=tempfile.mkdtemp(),
                                             process_group_options=CommConfig().process_group_options)
        contexts[cp, tp] = par, ctx
    par, ctx = contexts[cp, tp]
    cfg, table = model_config(ex,"varlen_default",par)
    if cp>1:
        cfg = ContextParallelTransform(inner_attention_map={
            VarlenInnerAttention:UlyssesVarlenInnerAttention}).transform(cfg)
    if async_tp:
        from torchtitan.config.transform.async_tensor_parallel import AsyncTensorParallelTransform
        cfg = AsyncTensorParallelTransform(enable_sequence_parallel=True,
                                           disable_inplace_wgrad_accum=True).transform(cfg)
    for layer in cfg.layers:
        layer.attention.inner_attention.sdpa_backends = ["FLASH_ATTENTION"]
    with ctx.activate_spmd(), torch.device("meta"), utils.set_default_dtype(torch.bfloat16):
        model = cfg.build()
    model.tok_embeddings, model.norm, model.lm_head = None, None, None
    prec = PrecisionConfig(dtype="bfloat16", reduce_dtype="bfloat16")
    model = model.parallelize(parallelism_context=ctx, precision=prec,
                              parallelism=par, local_compile=cfg.local_compile, activation_remat=None,
                              dump_folder=tempfile.mkdtemp())
    with ctx.activate_spmd():
        model.to_empty(device="cuda")
        model.init_weights(buffer_device=None)
    loaded = load(model,cfg,ex)
    model.train()
    layers = list(model.layers.values())
    if len(layers) != len(ex["layers"]):
        raise ValueError("incomplete decoder stack")

    if explicit:
        for left, right in zip(layers, layers[1:]):
            left.set_modules_to_forward_prefetch([right])
            right.set_modules_to_backward_prefetch([left])
    n = seq // world
    x = ex["x"][rank*n:(rank+1)*n].to("cuda",torch.bfloat16).contiguous()
    start = rank//tp * (seq//cp)
    positions = torch.arange(start,start+seq//cp,device="cuda")
    inner = cfg.layers[0].attention.inner_attention
    with ctx.activate_spmd():
        meta = {type(model.layers["0"].attention.inner_attention):inner.build_attention_metadata(
            torch.arange(seq,device="cuda"),max_context_length=seq)}

    adapter = type(model).state_dict_adapter_cls(cfg, None)

    def hf_values(idx, grad):
        native = {}
        for key, p in layers[idx].named_parameters():
            v = p.grad if grad else p
            if v is None or v.dtype != torch.bfloat16 or getattr(p, "placements", ()) != getattr(v, "placements", ()):
                raise ValueError((idx, key, grad))
            native["layers.0." + key] = v.full_tensor() if hasattr(v, "full_tensor") else v
        return {k.removeprefix("model.layers.0."): v for k, v in adapter.to_hf(native).items()}

    with torch.no_grad():
        cos, sin = ex["cos"].chunk(2, -1), ex["sin"].chunk(2, -1)
        if not torch.equal(*cos) or not torch.equal(*sin):
            raise ValueError("inconsistent rotary halves")
        exact = torch.complex(cos[0].float(), sin[0].float()).cuda()
        for idx, layer in enumerate(layers):
            ref = ex["layers"][idx]
            restored = hf_values(idx, False)
            if restored.keys() != ref.keys() or any(not torch.equal(v, ref[k].cuda()) for k, v in restored.items()):
                raise ValueError(("weight round trip", idx))
            del restored
            cache = layer.attention.rope.cache
            if cache.shape != exact.shape:
                raise ValueError((cache.shape, exact.shape))
            cache.copy_(exact)
            if not torch.equal(cache, exact):
                raise ValueError("rotary cache mismatch")

    activations, gradients = {}, {}
    marker = None

    def observe_grad(key, grad):
        gradients[key] = grad.detach()
        if marker and key < len(layers):
            marker(f"B {key} dx")

    def observe(i):
        def save(layer, args, output):
            activations[i] = output.detach()
            if marker:
                marker(f"F {i} x")
            output.register_hook(lambda grad: observe_grad(i + 1, grad))
        return save
    hooks = [lay.register_forward_hook(observe(i)) for i, lay in enumerate(layers)]
    params = list(model.parameters())
    x.requires_grad_(True)
    dy = ex["dX1"][rank*n:(rank+1)*n].to("cuda", torch.bfloat16).contiguous()

    def step(mark=None):
        nonlocal marker
        marker = mark
        if marker:
            handles = [p.register_post_accumulate_grad_hook(lambda param, i=i, key=key: mark(f"B {i} {key}"))
                       for i, layer in enumerate(layers) for key, p in layer.named_parameters()]
        for p in params:
            p.grad = None
        x.grad = None
        with torch.enable_grad(), ctx.activate_spmd():
            y = model(x, positions, meta)
            sync.barrier()
            y.backward(dy)
        if marker:
            marker("B 0 dx")
            for handle in handles:
                handle.remove()
        marker = None
        sync.barrier()
        gradients[0] = x.grad

    def resident():
        return {k: (p.to_local() if hasattr(p, "to_local") else p).numel() for k,p in model.named_parameters()}

    held = resident()
    for k, p in model.named_parameters():
        if p.ndim >= 2 and held[k] * world != p.numel():
            raise ValueError(("resident fraction", k, held[k], p.numel()))
    layout = {k:(str(p.dtype),str(getattr(p,"placements",()))) for k,p in model.named_parameters()}
    info = dict(cp=cp,tp=tp,async_tp=async_tp,loaded=loaded,rope_equal=True,weights_equal=True,
                table=[list(map(str,r)) for r in table],resident=resident(),layout=layout,
                attention=type(model.layers["0"].attention.inner_attention).__qualname__,
                regions=list(cfg.local_compile.regions),flash_impl=torch.nn.attention.current_flash_attention_impl(),
                precision=str(prec),parallelism=str(par))
    info["explicit"] = explicit
    return step, activations, gradients, hf_values, info, hooks


def main(out, path, mode, attn, action):
    rank, world = int(os.environ["RANK"]), int(os.environ["WORLD_SIZE"])
    torch.cuda.set_device(int(os.environ.get("LOCAL_RANK", rank)))
    dist.init_process_group("nccl", device_id=torch.device("cuda", torch.cuda.current_device()))
    torch.set_grad_enabled(False)
    from torchtitan.config.configs import PrecisionConfig
    from torchtitan.config.parallelism import ParallelismConfig
    from torchtitan.distributed.parallelism_context import DistributedTopology, ParallelismContext
    from torchtitan.tools import utils
    t0 = time.time()
    ex = torch.load(path, mmap=True, weights_only=True)
    seq = ex["seq"]
    n = seq // world
    par = ParallelismConfig(tensor_parallel_degree=world, data_parallel_shard_degree=1, enable_sequence_parallel=True)
    ctx = ParallelismContext.from_config(par, DistributedTopology(world_size=world), dump_folder=tempfile.mkdtemp())
    cfg, table = model_config(ex, attn, par)
    if mode == "async_tp":
        from torchtitan.config.transform.async_tensor_parallel import AsyncTensorParallelTransform
        # inference: no weight gradient to accumulate in place
        cfg = AsyncTensorParallelTransform(enable_sequence_parallel=True,
                                           disable_inplace_wgrad_accum=True).transform(cfg)
    with ctx.activate_spmd(), torch.device("meta"), utils.set_default_dtype(torch.bfloat16):
        model = cfg.build()
    model = model.parallelize(parallelism_context=ctx, precision=PrecisionConfig(dtype="bfloat16"), parallelism=par,
                              local_compile=cfg.local_compile, activation_remat=None, dump_folder=tempfile.mkdtemp())
    with ctx.activate_spmd():
        model.to_empty(device="cuda")
        model.init_weights(buffer_device=None)
    loaded = load(model, cfg, ex)
    model.eval()
    block = model.layers["0"]
    x = ex["x"][rank * n:(rank + 1) * n].to("cuda", torch.bfloat16).contiguous()
    positions = torch.arange(seq, device="cuda")
    with ctx.activate_spmd():
        meta = cfg.layers[0].attention.inner_attention.build_attention_metadata(positions, max_context_length=seq)
    resident = sum(p.to_local().numel() if hasattr(p, "to_local") else p.numel() for p in block.parameters())

    def fwd():
        with ctx.activate_spmd(), torch.inference_mode():
            return block(x, meta, positions)

    for _ in range(2):
        y = fwd()
    torch.cuda.synchronize()
    row = dict(baseline=f"torchtitan_{mode}", case=ex["case"], seq=seq, attn=attn, world=world,
               local_compile_regions=list(cfg.local_compile.regions), resident_params_per_rank=resident,
               loaded=loaded, field_table=[list(map(str, r)) for r in table], setup_s=time.time() - t0,
               export_selfcheck_err=ex["selfcheck_err"], export_bf16_ref_err=ex["bf16_ref_err"],
               rel_err_eager=gathered_error(y, ex["ref"], rank, world),
               **(profiled_names(fwd) if action != "profile" else {}))   # CUPTI: not under nsys
    dist.barrier()
    check, gr = graph_check(fwd, ex["ref"], rank, world)
    row.update(check, nccl_env={k: v for k, v in os.environ.items() if k.startswith("NCCL_")})
    if action == "profile":
        if gr is None:
            raise SystemExit("--profile needs a captured graph")
        profile(gr)
    elif action == "time":
        row["timing"] = measure(gr, fwd)
    if rank == 0:
        print(json.dumps(row), flush=True)
        with open(out, "a") as f:
            f.write(json.dumps(row) + "\n")
    # the graph holds NCCL work: free it before the communicators go (with NCCL's default graph buffer registration
    # destroy_process_group otherwise waits forever)
    del gr
    torch.cuda.synchronize()
    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("export")
    ap.add_argument("--mode", required=True, choices=("tp_sp", "async_tp"))
    ap.add_argument("--attn", required=True, choices=("varlen_cudnn", "varlen_default", "flex"))
    ap.add_argument("--action", default="gate", choices=("gate", "time", "profile"),
                    help="gate only; or then time the forward (gate.measure); or nsys-profile 5 graph replays")
    a = ap.parse_args()
    main(a.out, a.export, a.mode, a.attn, a.action)
