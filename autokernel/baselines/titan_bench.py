"""TorchTitan 0.4.0 training-step baseline for the tier-3 whole models (paper_notes/EVAL_SPEC.md §6): Llama-3 8B training
(l8b_train_model_T8192: B 8 x S 1024) and Qwen3-30B-A3B training (qwen3moe_train_model_M16384: one sequence of 16384
tokens), on TorchTitan's own models, parallelisms and kernels.  One configuration per process (torchrun); the sweep is
scripts/titan_sweep.sh.  A step = forward + backward (+ TorchTitan's grad clip) + AdamW on fp32 master weights with bf16
compute, synthetic tokens; time = median of --steps after --warmup, the slowest rank; peak memory of the slowest rank.

Model differences from our graphs, kept on purpose so TorchTitan runs its own code paths: Llama-3 8B identical shapes
(e 4096, 32 x 128 heads, 8 KV heads, f 14336, vocab 128256); Qwen3-30B-A3B as our W3 stack: 48 layers, e 2048, 128
experts x 768, top-8, vocab 151936, attention MHA 32 x 128 (TorchTitan's flavor uses 4 KV heads: --qwen_kv 4 for that),
TorchTitan's Qwen3 q/k norm kept (two small row ops per layer that our graph does not have).

Knobs (--knobs JSON): tls_fix (true: _share_spmd_tls), dp_shard (-1 = rest), tp, sp, cp, cp_style ("ulysses": head all-to-all | "allgather": all-gather
K / V, flex attention only), ep, async_tp, attn ("varlen" | "flex" | "sdpa"), remat
("default" | "full" | "none"), compile, cuda_graphs, reshard ("default" | "always" | "never"), reduce ("float32");
the step our llama_train workload traces (workloads/titan_train.py): flavor (llama3_8b: TorchTitan's Llama3 flavor,
default "8B"), layers (the flavor's first `layers`; default all), rope ("complex": the flavor's | "cossin": TorchTitan's
CosSinRoPE as titan_train), clip (false: no gradient clipping -- a clipper that returns a zero norm, TorchTitan's
gradient_clipper extension point), lr, weight_decay (AdamW; defaults 3e-4, 0.1).
usage: torchrun --nproc_per_node=8 -m autokernel.baselines.titan_bench --model llama3_8b --batch 8 --seq 1024 \
           --knobs '{"tp": 2}' --out bl_titan.jsonl"""
import argparse
import json
import os
import statistics
import tempfile
import time

import torch
import torch.distributed as dist

DEFAULT = dict(dp_shard=-1, tp=1, sp=True, cp=1, cp_style="ulysses", ep=1, async_tp=False,
               attn=os.environ.get("TITAN_ATTN", "varlen"),   # varlen: FA3 (flash_attn_interface) on Hopper; flex otherwise
               remat="default", compile=True, cuda_graphs=True, reshard="default", reduce="float32", tls_fix=True,
               flavor="8B", layers=None, rope="complex", clip=True, lr=3e-4, weight_decay=0.1)
VOCAB = {"llama3_8b": 128256, "qwen3_30b_a3b": 151936}
WORKLOAD = {"llama3_8b": "l8b_train_model_T8192", "qwen3_30b_a3b": "qwen3moe_train_model_M16384"}


def _share_spmd_tls():
    """TorchTitan keeps its SPMD mesh state in threading.local, but PyTorch replays activation recompute on the autograd
    device thread, which sees none of it (TP / EP / CP + remat fail: "CP attention requires an active multi-rank CP mesh
    axis", "matrix batch sizes have to match"): make it process-global -- the main thread is blocked in backward()
    while the autograd thread replays (motiv/agent/train/refs/titan.py, the same fix)"""
    import types
    import spmd_types._state as sst
    import torchtitan.distributed.spmd_types as tst
    for mod, name in ((tst, "_MESH_TLS"), (sst, "_tls")):
        old = getattr(mod, name)
        if not isinstance(old, types.SimpleNamespace):
            setattr(mod, name, types.SimpleNamespace(**vars(old)))


def _no_clip():
    """a TorchTitan gradient clipper that does not clip (knob clip false): the pre-clip norm it returns, which the
    optimizer only checks for finiteness, is zero"""
    from dataclasses import dataclass

    from torchtitan.components.optim.optim import GradientClipper

    class NoClip(GradientClipper):
        @dataclass(kw_only=True, slots=True)
        class Config(GradientClipper.Config):
            pass

        def clip_grad_norm_(self, parameters, max_norm, *, parallelism_context):
            return torch.zeros((), device=torch.device("cuda", torch.cuda.current_device()))
    return NoClip


def model_config(name, seq, par, attn, qwen_kv, k=None):
    if name == "llama3_8b":
        k = k or DEFAULT
        if k["rope"] == "cossin" or k["layers"] is not None or k["flavor"] != "8B":
            if k["rope"] != "cossin":
                raise ValueError("flavor / layers knobs: with rope cossin (workloads/titan_train.model_config)")
            from autokernel.workloads.titan_train import model_config as train_config
            return train_config(k["flavor"], seq, k["layers"], parallelism=par, attn_backend=attn, traced=False)
        from torchtitan.models.llama3.flavors import build_model_config
        return build_model_config("8B", parallelism=par, seq_len=seq, attn_backend=attn)
    if name == "qwen3_30b_a3b":
        import torchtitan.models.qwen3.flavors as F
        cfg = F._30b_a3b(attn, seq_len=seq, parallelism=par)
        if qwen_kv != 4:                 # our W3 keeps MHA: rebuild the layers with qwen_kv KV heads
            from torchtitan.models.common import CosSinRoPE
            cfg.layers = F._build_qwen3_moe_layers(
                n_layers=48, dim=2048, n_heads=32, n_kv_heads=qwen_kv, head_dim=128, moe_hidden_dim=768, num_experts=128,
                top_k=8, attn_backend=attn, rope=CosSinRoPE.Config(dim=128, max_context_length=seq, theta=1000000.0),
                enable_sp=par.enable_sequence_parallel, enable_ep=par.expert_parallel_degree > 1)
        return cfg
    raise ValueError(name)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=sorted(VOCAB))
    ap.add_argument("--batch", type=int, required=True)
    ap.add_argument("--seq", type=int, required=True)
    ap.add_argument("--knobs", default="{}")
    ap.add_argument("--qwen_kv", type=int, default=32)
    ap.add_argument("--warmup", type=int, default=3)
    ap.add_argument("--steps", type=int, default=10)
    ap.add_argument("--out", default="")
    args = ap.parse_args()
    k = dict(DEFAULT, **json.loads(args.knobs))
    rank, world = int(os.environ["RANK"]), int(os.environ["WORLD_SIZE"])
    torch.cuda.set_device(int(os.environ.get("LOCAL_RANK", rank)))
    rec = dict(impl="torchtitan", workload=WORKLOAD[args.model], model=args.model, batch=args.batch, seq=args.seq,
               knobs=k, world=world)
    if k["rope"] == "cossin":            # (the step of our llama_train workload: its own label)
        rec["workload"] = f"llama_train {k['flavor']} L{k['layers'] or 'all'} S{args.seq} B{args.batch}"
    t0 = time.time()
    try:
        if k["tls_fix"]:
            _share_spmd_tls()
        from torchtitan.components.data.types import TokenizedTrainingMicrobatch
        from torchtitan.components.loss import CrossEntropyLoss
        from torchtitan.components.optim.lr_scheduler import LRSchedulersContainer
        from torchtitan.components.optim.optim import Optim
        from torchtitan.components.optim.optimizer import AdamW, OptimizersContainer
        from torchtitan.config.configs import TrainingConfig
        from torchtitan.config.parallelism import ParallelismConfig
        from torchtitan.distributed.activation_remat import DefaultActivationRematConfig, FullActivationRematConfig
        from torchtitan.training_engine import TrainingEngine
        par = ParallelismConfig(data_parallel_shard_degree=k["dp_shard"], tensor_parallel_degree=k["tp"],
                                enable_sequence_parallel=k["sp"], context_parallel_degree=k["cp"],
                                expert_parallel_degree=k["ep"], fsdp_reshard_after_forward=k["reshard"])
        dp = world // (k["tp"] * k["cp"])
        if args.batch % dp:
            raise ValueError(f"batch {args.batch} not divisible by the data-parallel degree {dp}")
        b = args.batch // dp
        mc = model_config(args.model, args.seq, par, k["attn"], args.qwen_kv, k)
        vocab = mc.vocab_size
        if k["async_tp"] and k["tp"] > 1:
            from torchtitan.config.transform import AsyncTensorParallelTransform
            mc = AsyncTensorParallelTransform(enable_sequence_parallel=k["sp"], disable_inplace_wgrad_accum=True).transform(mc)
        if k["cp"] > 1:
            from torchtitan.config.transform.context_parallel import ContextParallelTransform
            from torchtitan.models.common.attention import cp_attention as C
            from torchtitan.models.common.attention.attention import FlexInnerAttention, VarlenInnerAttention
            amap = {VarlenInnerAttention: C.UlyssesVarlenInnerAttention,
                    FlexInnerAttention: C.UlyssesFlexInnerAttention if k["cp_style"] == "ulysses" else C.AllGatherKVFlexInnerAttention}
            mc = ContextParallelTransform(inner_attention_map=amap).transform(mc)
        if not k["compile"]:
            mc.local_compile_regions = []
        remat = {"default": DefaultActivationRematConfig(), "full": FullActivationRematConfig(), "none": None}[k["remat"]]
        clip = {} if k["clip"] else dict(gradient_clipper=_no_clip().Config())
        ecfg = TrainingEngine.Config(
            optim=Optim.Config(
                optimizer=OptimizersContainer.Config(optimizers=[AdamW.Config(pattern=".*", lr=k["lr"], betas=(0.9, 0.95),
                                                                              eps=1e-8, weight_decay=k["weight_decay"])]),
                lr_scheduler=LRSchedulersContainer.Config(warmup_steps=0, decay_ratio=0.0), max_norm=1.0, **clip),
            training=TrainingConfig(num_tokens_per_microbatch_per_dp_rank=b * args.seq, max_context_length=args.seq,
                                    steps=100000, dtype="float32", mixed_precision_param="bfloat16",
                                    mixed_precision_reduce=k["reduce"], disable_cuda_graphs=not k["cuda_graphs"]),
            parallelism=par, activation_remat=remat,
            loss=CrossEntropyLoss.Config(global_vocab_size=vocab))
        out_dir = tempfile.mkdtemp(prefix="titan_bench_")
        engine = ecfg.build(model_config=mc, max_num_documents=b, output_dir=out_dir)
        engine.initialize(hf_assets_path=out_dir)
        pc = engine.parallelism_context
        dp_rank = pc.get_mesh("dp").get_local_rank() if pc.dp_enabled else 0
        dev = torch.device("cuda", torch.cuda.current_device())
        gen = torch.Generator(device=dev).manual_seed(0)
        tokens = torch.randint(0, vocab, (args.batch, args.seq + 1), generator=gen, device=dev)
        rows = tokens[dp_rank * b:(dp_rank + 1) * b]
        cnt = torch.tensor(b * args.seq, device=dev)
        gcnt = torch.tensor(float(args.batch * args.seq), device=dev)
        mb = TokenizedTrainingMicrobatch(input=rows[:, :-1].reshape(-1), labels=rows[:, 1:].reshape(-1),
                                         positions=torch.arange(args.seq, device=dev).repeat(b),
                                         padding_mask=torch.zeros(b * args.seq, dtype=torch.bool, device=dev),
                                         loss_token_counts=cnt, routing_token_counts=cnt.view(1))

        def step():
            engine.forward_backward(microbatch_groups=[[mb]], global_loss_token_counts=gcnt,
                                    global_routing_token_counts=gcnt.view(1))
            engine.optim_step()

        for _ in range(args.warmup):
            step()
        torch.cuda.synchronize()
        dist.barrier()
        torch.cuda.reset_peak_memory_stats()
        ts = []
        for _ in range(args.steps):
            a, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            a.record()
            step()
            e.record()
            e.synchronize()
            ts.append(a.elapsed_time(e))
        ms = torch.tensor([statistics.median(ts), torch.cuda.max_memory_allocated() / 2 ** 30], device=dev)
        dist.all_reduce(ms, op=dist.ReduceOp.MAX)
        rec.update(status="OK", ms=float(ms[0]), peak_GiB=float(ms[1]), steps=args.steps, setup_s=time.time() - t0)
    except Exception as ex:  # noqa: BLE001 (an infeasible configuration is a row, not a crash of the sweep)
        rec.update(status="ERR", error=f"{type(ex).__name__}: {str(ex)[:300]}", setup_s=time.time() - t0)
        if rank == 0:
            import traceback
            traceback.print_exc()
    if rank == 0:
        print(json.dumps(rec), flush=True)
        if args.out:
            with open(args.out, "a") as f:
                f.write(json.dumps(rec) + "\n")
    os._exit(0)


if __name__ == "__main__":
    if not dist.is_initialized():
        dist.init_process_group("nccl")
    main()
