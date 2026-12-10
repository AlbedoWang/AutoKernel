"""P3 baseline: DeepSpeed-Ulysses on one decoder layer -- the upstream Hugging Face layer the case traces (Llama-3-8B
layer 0 for C4; DeepSeek-V3 layer 0, dense MLP + naive MLA, for C6), its core attention wrapped in upstream
deepspeed.sequence.layer.DistributedAttention (heads scattered, sequence gathered, local SDPA through transformers'
sdpa_attention_forward, back), registered through transformers' AttentionInterface.  The numeric gate only (no timing).

Per rank r of 8: the tokens [r S/8, (r+1) S/8) of X0 (the registry's sequence-sharded contract), the layer's rotary
tables for those positions from the model's own rotary module, the layer under torch.compile, forward under
torch.inference_mode.  Weights:
  replicated  every rank holds the full layer (the ideal upper bound)
  fsdp        torch FSDP2 fully_shard of the layer over the 8 ranks (1/N resident; the all-gathers run inside each
              forward, reshard_after_forward=True)
Attention backend:
  cudnn       sdpa_kernel(SDPBackend.CUDNN_ATTENTION) around warm-up, compile and runs (matched to execute.py)
  default     no backend selection (what torch SDPA dispatches to); the attention kernels that ran are recorded
Records (one JSON line): the export's case / S, rel_error of the gathered output vs the export's fp32 reference, the
attention kernels of one profiled forward (rank 0's), and whether one forward captures in an outer CUDA graph and its
replay's rel_error.
usage: torchrun --nproc_per_node=8 ulysses.py OUT.jsonl EXPORT.pt --weights {replicated,fsdp}
       --backend {cudnn,default}   (ds_env; unset LD_LIBRARY_PATH)"""
import argparse
import contextlib
import json
import os
import time

import torch
import torch.distributed as dist
from torch.nn.attention import SDPBackend, sdpa_kernel

from proto.ir_study.h100_anchor.native_baselines.gate import (gathered_error, graph_check, measure, profile,
                                                             profiled_names)

def register_ulysses(group):
    """the name of a transformers attention function: q / k / v [b, h, s_local, d] -> DistributedAttention over the
    sequence group ([b, s, h, d], scatter heads 2, gather sequence 1) around transformers' sdpa_attention_forward"""
    from deepspeed.sequence.layer import DistributedAttention
    from transformers import AttentionInterface
    from transformers.integrations.sdpa_attention import sdpa_attention_forward

    def local(q, k, v, module, scaling):
        out, _ = sdpa_attention_forward(module, q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), None,
                                        scaling=scaling, is_causal=True)
        return out

    dist_attn = DistributedAttention(local, group, scatter_idx=2, gather_idx=1)

    def ulysses(module, query, key, value, attention_mask, scaling=None, dropout=0.0, **kwargs):
        if attention_mask is not None or dropout:
            raise ValueError("Ulysses gate: causal prefill without a mask or dropout only")
        out = dist_attn(query.transpose(1, 2), key.transpose(1, 2), value.transpose(1, 2), 0, None, module, scaling)
        return out, None

    AttentionInterface.register("ds_ulysses", ulysses)
    return "ds_ulysses"


def build(ex, attn):
    """(the decoder layer in bf16, the model's rotary module) from the export's config and weights on this GPU; the
    rotary module keeps its fp32 inv_freq (cast to bf16 it would round the angles: position p off by p * 2^-9 rad at
    the highest frequency) and returns tables in the input's dtype"""
    from transformers import DeepseekV3Config, DeepseekV3Model, LlamaConfig, LlamaModel
    cls, mcls = (LlamaConfig, LlamaModel) if ex["model"] == "llama_prefill" else (DeepseekV3Config, DeepseekV3Model)
    cfg = cls.from_dict(ex["config"])
    cfg._attn_implementation = attn
    with torch.device("cuda"):
        model = mcls(cfg).eval()
    layer, rotary = model.layers[0].to(torch.bfloat16), model.rotary_emb
    layer.load_state_dict({k: v.to(torch.bfloat16) for k, v in ex["hf"].items()}, strict=True)
    return cfg, layer, rotary


def field_table(ex, layer, rotary):
    """(field, traced HF config, the built module's value) rows, read off the module (rule 1)"""
    c, att = ex["config"], layer.self_attn
    inv_freq_theta = rotary.inv_freq[1].item() ** -rotary.inv_freq.numel()      # inv_freq[i] = theta^(-2i/d)
    rows = [("hidden_size", c["hidden_size"], layer.hidden_size),
            ("rms_norm_eps", c["rms_norm_eps"], (layer.input_layernorm.variance_epsilon,
                                                 layer.post_attention_layernorm.variance_epsilon)),
            ("intermediate_size", c["intermediate_size"], layer.mlp.intermediate_size),
            ("num_attention_heads", c["num_attention_heads"], att.config.num_attention_heads),
            ("rope_theta (from rotary inv_freq[1])", c["rope_parameters"]["rope_theta"], round(inv_freq_theta, 3)),
            ("rope_type", c["rope_parameters"].get("rope_type", "default"), getattr(rotary, "rope_type", None)),
            ("max_position_embeddings / S", ex["seq"], c["max_position_embeddings"]),
            ("softmax scale", None, att.scaling)]
    if ex["model"] == "llama_prefill":
        rows += [("num_key_value_heads", c["num_key_value_heads"], att.config.num_key_value_heads),
                 ("head_dim", c["hidden_size"] // c["num_attention_heads"], att.head_dim)]
    else:
        rows += [(k, c[k], getattr(att, k)) for k in ("q_lora_rank", "kv_lora_rank", "qk_nope_head_dim",
                                                      "qk_rope_head_dim", "v_head_dim")]
        rows += [("rope_interleave", c["rope_interleave"], att.config.rope_interleave)]
    return [list(map(str, r)) for r in rows]


def main(out, path, weights, backend, action):
    rank, world = int(os.environ["RANK"]), int(os.environ["WORLD_SIZE"])
    torch.cuda.set_device(int(os.environ.get("LOCAL_RANK", rank)))
    dist.init_process_group("nccl", device_id=torch.device("cuda", torch.cuda.current_device()))
    import deepspeed
    deepspeed.init_distributed(dist_backend="nccl")      # deepspeed.comm over the torch.distributed world above
    torch.set_grad_enabled(False)
    t0 = time.time()
    ex = torch.load(path, mmap=True, weights_only=True)
    seq = ex["seq"]
    if seq % world:
        raise SystemExit(f"S={seq} is not divisible by {world}")
    n = seq // world
    cfg, layer, rotary = build(ex, register_ulysses(dist.group.WORLD))
    table = field_table(ex, layer, rotary)
    if weights == "fsdp":
        from torch.distributed.device_mesh import init_device_mesh
        from torch.distributed.fsdp import fully_shard
        fully_shard(layer, mesh=init_device_mesh("cuda", (world,)), reshard_after_forward=True)
    elif weights != "replicated":
        raise SystemExit(f"unknown --weights {weights}")
    resident = sum(p.to_local().numel() if hasattr(p, "to_local") else p.numel() for p in layer.parameters())
    x = ex["x"][rank * n:(rank + 1) * n].to("cuda", torch.bfloat16).reshape(1, n, -1)
    pos = torch.arange(rank * n, (rank + 1) * n, device="cuda").unsqueeze(0)
    cos, sin = rotary(x, pos)
    compiled = torch.compile(layer)
    ctx = (lambda: sdpa_kernel([SDPBackend.CUDNN_ATTENTION])) if backend == "cudnn" else contextlib.nullcontext
    if backend not in ("cudnn", "default"):
        raise SystemExit(f"unknown --backend {backend}")

    def fwd(inp):
        with torch.inference_mode(), ctx():
            return compiled(inp, attention_mask=None, position_ids=pos, past_key_values=None, use_cache=False,
                            position_embeddings=(cos, sin))

    for _ in range(2):
        y = fwd(x)
    torch.cuda.synchronize()
    row = dict(baseline="deepspeed_ulysses", case=ex["case"], seq=seq, weights=weights, backend=backend,
               world=world, resident_params_per_rank=resident, field_table=table, setup_s=time.time() - t0,
               export_selfcheck_err=ex["selfcheck_err"], export_bf16_ref_err=ex["bf16_ref_err"],
               rel_err_eager=gathered_error(y, ex["ref"], rank, world),
               **(profiled_names(lambda: fwd(x)) if action != "profile" else {}))   # CUPTI: not under nsys
    dist.barrier()
    check, gr = graph_check(lambda: fwd(x), ex["ref"], rank, world)
    row.update(check, nccl_env={k: v for k, v in os.environ.items() if k.startswith("NCCL_")})
    if action == "profile":
        if gr is None:
            raise SystemExit("--profile needs a captured graph")
        profile(gr)
    elif action == "time":
        row["timing"] = measure(gr, lambda: fwd(x))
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
    ap.add_argument("--weights", required=True, choices=("replicated", "fsdp"))
    ap.add_argument("--backend", required=True, choices=("cudnn", "default"))
    ap.add_argument("--action", default="gate", choices=("gate", "time", "profile"),
                    help="gate only; or then time the forward (gate.measure); or nsys-profile 5 graph replays")
    a = ap.parse_args()
    main(a.out, a.export, a.weights, a.backend, a.action)
