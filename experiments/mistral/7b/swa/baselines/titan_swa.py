"""TorchTitan TP and context-parallel baselines for a single Mistral sliding-window block."""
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
    from torchtitan.models.common.attention import SlidingWindowVarlenInnerAttention
    att.inner_attention = SlidingWindowVarlenInnerAttention.Config(
        sliding_window_size=hf["sliding_window"],sdpa_backends=["FLASH_ATTENTION"])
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


def main(out, path, mode, attn, action):
    rank, world = int(os.environ["RANK"]), int(os.environ["WORLD_SIZE"])
    torch.cuda.set_device(int(os.environ.get("LOCAL_RANK", rank)))
    dist.init_process_group("nccl", device_id=torch.device("cuda", torch.cuda.current_device()))
    torch.set_grad_enabled(False)
    from torchtitan.config.configs import PrecisionConfig, CommConfig
    from torchtitan.config.parallelism import ParallelismConfig
    from torchtitan.distributed.parallelism_context import DistributedTopology, ParallelismContext
    from torchtitan.tools import utils
    t0 = time.time()
    ex = torch.load(path, mmap=True, weights_only=True)
    seq = ex["seq"]
    n = seq // world
    torch.nn.attention.activate_flash_attention_impl("FA3")
    cp = world if mode in ("ulysses", "allgather") else 1
    tp = world // cp
    par = ParallelismConfig(tensor_parallel_degree=tp,context_parallel_degree=cp,
                            data_parallel_shard_degree=1, enable_sequence_parallel=tp>1)
    par.storage_sharding.reshard_after_forward="always"
    ctx = ParallelismContext.from_config(par, DistributedTopology(world_size=world), dump_folder=tempfile.mkdtemp(), process_group_options=CommConfig().process_group_options)
    cfg, table = model_config(ex, attn, par)
    if cp > 1:
        from torchtitan.config.transform import ContextParallelTransform
        from torchtitan.models.common.attention import SlidingWindowVarlenInnerAttention
        from torchtitan.models.common.attention.cp_attention import (UlyssesSlidingWindowVarlenInnerAttention,
                                                                   AllGatherKVSlidingWindowVarlenInnerAttention)
        kind = UlyssesSlidingWindowVarlenInnerAttention if mode=="ulysses" else AllGatherKVSlidingWindowVarlenInnerAttention
        cfg = ContextParallelTransform(inner_attention_map={SlidingWindowVarlenInnerAttention:kind}).transform(cfg)
    if mode == "async_tp":
        from torchtitan.config.transform.async_tensor_parallel import AsyncTensorParallelTransform
        # inference: no weight gradient to accumulate in place
        cfg = AsyncTensorParallelTransform(enable_sequence_parallel=True,
                                           disable_inplace_wgrad_accum=True).transform(cfg)
    with ctx.activate_spmd(), torch.device("meta"), utils.set_default_dtype(torch.bfloat16):
        model = cfg.build()
    model.tok_embeddings, model.norm, model.lm_head = None, None, None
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
    inner=block.attention.inner_attention
    with ctx.activate_spmd():
        metadata = cfg.layers[0].attention.inner_attention.build_attention_metadata(positions, max_context_length=seq)
        assert tuple(metadata.window_size)==(ex['config']['sliding_window']-1,0)
        if cp>1:
            metadata=inner.prepare_cp_metadata(metadata,permutation=None)
            positions=positions.chunk(cp)[rank//tp].contiguous()
        meta={type(inner):metadata}
    local={}
    with torch.no_grad():
        exact = torch.complex(ex["cos"].chunk(2,-1)[0].bfloat16().float(),ex["sin"].chunk(2,-1)[0].bfloat16().float()).cuda()
        cache=block.attention.rope.cache
        cache.copy_(exact)
        assert torch.equal(cache,exact)
        native={}
        for k,p in block.named_parameters():
            v=p.to_local() if hasattr(p,"to_local") else p
            local[k]=[list(p.shape),list(v.shape),str(p.dtype)]
            assert p.ndim<2 or v.numel()*world==p.numel(),local
            native["layers.0."+k]=p.full_tensor() if hasattr(p,"full_tensor") else p
        restored=type(model).state_dict_adapter_cls(cfg,None).to_hf(native)
        for k,w in ex["hf"].items():
            assert torch.equal(restored["model.layers.0."+k],w.cuda().bfloat16()),k
        del restored,native
    resident = sum(p.to_local().numel() if hasattr(p, "to_local") else p.numel() for p in block.parameters())

    def fwd():
        with ctx.activate_spmd(), torch.inference_mode():
            return model(x, positions, meta)

    for _ in range(2):
        y = fwd()
    torch.cuda.synchronize()
    row = dict(baseline=f"torchtitan_{mode}", case=ex["case"], seq=seq, attn=attn, world=world, layouts=local, inner=type(inner).__name__,window=list(metadata.window_size),
               local_compile_regions=list(cfg.local_compile.regions), resident_params_per_rank=resident,
               loaded=loaded, field_table=[list(map(str, r)) for r in table], setup_s=time.time() - t0,
               export_selfcheck_err=ex["selfcheck_err"], export_bf16_ref_err=ex["bf16_ref_err"],
               rel_err_eager=gathered_error(y, ex["ref"], rank, world),
               **(profiled_names(fwd) if action != "profile" else {}))   # CUPTI: not under nsys
    dist.barrier()
    check, gr = graph_check(fwd, ex["ref"], rank, world)
    row.update(check, nccl_env={k: v for k, v in os.environ.items() if k.startswith("NCCL_")})
    if gr is None or (rank==0 and max(row["rel_err_eager"],row["rel_err_graph"])>0.025):
        raise ValueError(row)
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
    ap.add_argument("--mode", required=True, choices=("tp_sp", "async_tp","ulysses","allgather"))
    ap.add_argument("--attn", required=True, choices=("varlen_cudnn", "varlen_default", "flex"))
    ap.add_argument("--action", default="gate", choices=("gate", "time", "profile"),
                    help="gate only; or then time the forward (gate.measure); or nsys-profile 5 graph replays")
    a = ap.parse_args()
    main(a.out, a.export, a.mode, a.attn, a.action)
