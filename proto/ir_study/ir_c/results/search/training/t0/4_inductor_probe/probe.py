"""T0.4 Inductor probe: one training step (forward + backward of 4 decoder layers, no optimizer) of TorchTitan main's
Llama-3 70B flavor truncated to 4 layers, under one arm's parallelism, on 8 GPUs.

Model: graph_trainer's flavor builder for the I arms (experiments/graph_trainer/llama3/flavors.py: the 70B flavor +
disable_inplace_wgrad_accum), TorchTitan's own (models/llama3/flavors.py) for N1; layers[:4]; tok_embeddings / norm /
lm_head None (a pipeline middle stage's shape: Decoder.forward passes the input through to the layers and returns
the last layer's output); inner attention VarlenInnerAttention with sdpa_backends ["FLASH_ATTENTION"] (FA3 activated
by TorchTitan on SM90), converted for CP by TorchTitan's ContextParallelTransform; RoPE as the flavor has it; bf16
parameters (PrecisionConfig dtype bfloat16), gradient reduction in the precision default (float32); full activation
remat (TorchTitan's FullActivationRematConfig: only the block input and the always-saved trailing residual add kept).
Token layout (every arm): one sequence (B=1, S); rank r holds tokens [r S/8, (r+1) S/8) of X0 / dY / X4 (mesh order cp
outer, tp inner: a CP shard is contiguous, SP splits it contiguously over TP); RoPE positions are the rank's CP shard
(tokens [c S/cp, (c+1) S/cp)), the varlen attention metadata is global (Ulysses keeps it global).
Arms (I: GraphTrainerLlama3Model.parallelize -> graph_trainer's apply_simple_fsdp, SimpleFSDP over the dp_shard x cp
mesh, TP as its non-dp mesh; torch.compile(inductor); Ulysses = ulysses_funcol.FuncolUlyssesVarlenInnerAttention, the
two exchanges as functional all_to_all_single.  N1: TorchTitan main, Llama3Model.parallelize with FSDP2 fully_shard
over dp_shard x cp through FullyShardConfig, TorchTitan's local_compile regions, CP = its UlyssesVarlenInnerAttention):
  I1      FSDP 8 x Ulysses CP 8; reorder_for_compute_comm_overlap False, reorder_for_peak_memory False (graph_trainer's
          apply_compile), aten_distributed_optimizations.enable_simple_overlap False (on by default in torch 2.15:
          _inductor/config.py class aten_distributed_optimizations) -- the no-overlap floor
  I1d     I1 with enable_simple_overlap at its default (the spec's literal I1)
  I2      FSDP 8 x Ulysses CP 8; reorder_for_compute_comm_overlap True, reorder_for_peak_memory True
  I4a     tp_model.TPFuncolLlama (hand-written layers on local tensors, functional collectives only, no DTensor /
          spmd_types / TorchTitan linears), I2's Inductor settings, cp 2 x tp 4: TP + SP on the 4-rank groups, FSDP +
          2-rank Ulysses on the 2-rank groups
  I4b     the same on TP + SP 8
  N1_cp8, N1_cp2tp4    FSDP2 x Ulysses (and TP + SP), FullyShardConfig's defaults (unshard_in_current_stream False:
          its explicit chain needs FSDPModule.set_unshard_in_current_stream, newer than torch 2.15.0); --prefetch
          explicit then chains a 1-layer forward / backward prefetch with the public FSDPModule API
          (set_modules_to_forward_prefetch / set_modules_to_backward_prefetch), implicit leaves FSDP2's own
  N1_tp8, N1_tp8_async TP + SP 8; synchronous, or AsyncTensorParallelTransform (symm_mem fused collectives)
Values: every parameter generated whole and deterministically (CUDA generator seeded by crc32 of its name; linear
weights randn / sqrt(in_features), norm weights 1 + 0.1 randn), rounded to bf16, then each rank keeps its local block
(compute_local_shape_and_global_offset of the arm's DTensor placement) -- identical values in every arm. X0 and dY:
seeded randn [S, 8192] bf16, split by the token layout.
Actions:
  gate     one step; gathers the output X4 (the ranks' token blocks in rank order) and every layer's dW
           (DTensor.full_tensor) and compares with the fp32 reference (ref.py's file): rel_error per tensor (one
           sequence, so the reduced dW is its gradient: no scaling)
  time     runtime/harness.time_graph on the eager-launched step: 5 warm-ups, 7 trials x 10 iterations, each trial the
           slowest rank; max_memory_allocated / reserved over the timed steps; Dynamo's graph-break counter; then one
           more step under torch.profiler (CUDA activity) for the attention kernels' names
  profile  3 steps inside cudaProfilerStart / Stop, NVTX "step k" / "fwd" / "bwd" ranges (nsys), then memsnap's
           snapshot step (outside the captured range, same process); N1 also gets per-layer
           NVTX start/end ranges "L<k> fwd" (module forward pre-hook -> forward hook) and "L<k> bwd" (from the hook
           on the gradient of the layer's output to the hook on the gradient of its input; layer 0's input needs no
           gradient: closed after backward)
  memsnap  one step under torch.cuda.memory._record_memory_history (python + C++ stacks), every rank's snapshot
           dumped to OUT's directory as memsnap_<arm>_<S>_rank<r>.pickle, for weights_alive.py; the unsharded byte
           size of every parameter on this arm recorded in the row
usage: torchrun --nproc_per_node=8 probe.py OUT.jsonl --arm ARM --seq S --action {gate,time,profile,memsnap}
       (profile also writes the memsnap pickles and the row's unsharded_param_bytes)
       [--reference REF.pt] [--prefetch {implicit,explicit}]   (titan_env; PYTHONPATH the repository for the harness)"""
import argparse
import json
import os
import tempfile
import time
import zlib

import torch
import torch.distributed as dist
import torch.nn.attention

ARMS = {"I1": dict(impl="simplefsdp", cp=8, tp=1, reorder=False, simple_overlap=False),
        "I1d": dict(impl="simplefsdp", cp=8, tp=1, reorder=False),
        "I2": dict(impl="simplefsdp", cp=8, tp=1, reorder=True),
        "I4a": dict(impl="tp_funcol", cp=2, tp=4, reorder=True),
        "I4b": dict(impl="tp_funcol", cp=1, tp=8, reorder=True),
        "N1_cp8": dict(impl="fsdp2", cp=8, tp=1),
        "N1_cp2tp4": dict(impl="fsdp2", cp=2, tp=4),
        "N1_tp8": dict(impl="fsdp2", cp=1, tp=8),
        "N1_tp8_async": dict(impl="fsdp2", cp=1, tp=8, async_tp=True)}
DIM, LAYERS = 8192, 4


def rel_error(x, ref):
    x, ref = x.float(), ref.float()
    return float((x - ref).norm() / (ref.norm() + 1e-30))


def full_value(name, shape, device="cuda"):
    """the deterministic whole value of parameter `name` (bf16-rounded)"""
    gen = torch.Generator(device=device).manual_seed(zlib.crc32(name.encode()))
    x = torch.randn(shape, generator=gen, device=device, dtype=torch.float32)
    x = 1.0 + 0.1 * x if name.endswith("norm.weight") else x / shape[-1] ** 0.5
    return x.to(torch.bfloat16)


def activation(tag, seq, device="cuda"):
    gen = torch.Generator(device=device).manual_seed(zlib.crc32(tag.encode()))
    return torch.randn(seq, DIM, generator=gen, device=device, dtype=torch.float32).to(torch.bfloat16)


def model_config(a, par, seq):
    """the flavor's config, layers[:4], FA3 forced, CP-converted (Ulysses) when cp > 1, AsyncTP when asked"""
    from torchtitan.config.transform import ContextParallelTransform
    from torchtitan.models.common.attention import VarlenInnerAttention
    if a["impl"] == "simplefsdp":
        from torchtitan.experiments.graph_trainer.llama3.flavors import build_model_config
        from ulysses_funcol import FuncolUlyssesVarlenInnerAttention as cp_attention
    elif a["impl"] == "tp_funcol":                 # the config only supplies dims, eps, RoPE and the metadata builder
        from torchtitan.models.llama3.flavors import build_model_config
        cfg = build_model_config("70B", parallelism=par, seq_len=seq, attn_backend="varlen")
        cfg.layers = cfg.layers[:LAYERS]
        return cfg
    else:
        from torchtitan.models.common.attention.cp_attention import UlyssesVarlenInnerAttention as cp_attention
        from torchtitan.models.llama3.flavors import build_model_config
    cfg = build_model_config("70B", parallelism=par, seq_len=seq, attn_backend="varlen")
    cfg.layers = cfg.layers[:LAYERS]
    cfg.local_compile.regions = [r for r in cfg.local_compile.regions if r != "loss"]      # registered by the trainer
    if a["cp"] > 1:
        cfg = ContextParallelTransform(inner_attention_map={VarlenInnerAttention: cp_attention}).transform(cfg)
    if a.get("async_tp"):
        from torchtitan.config.transform.async_tensor_parallel import AsyncTensorParallelTransform
        cfg = AsyncTensorParallelTransform(enable_sequence_parallel=True, disable_inplace_wgrad_accum=True).transform(cfg)
    for lay in cfg.layers:
        lay.attention.inner_attention.sdpa_backends = ["FLASH_ATTENTION"]
    return cfg


def parallelism(a, prefetch):
    """TorchTitan's parallelism config of the arm (FullyShardConfig at its defaults; prefetch is chained in build)"""
    del prefetch
    from torchtitan.config.parallelism import ParallelismConfig
    if a["impl"] == "tp_funcol":
        return ParallelismConfig()
    return ParallelismConfig(data_parallel_shard_degree=1, context_parallel_degree=a["cp"],
                             tensor_parallel_degree=a["tp"], enable_sequence_parallel=a["tp"] > 1)


def init_like_trainer(a, seq, prefetch):
    """the communication setup of TorchTitan's training engine (training_engine.py: configure_nccl_for_ulysses, then
    init_distributed with the default CommConfig) -- init_distributed also turns autograd multithreading off, which
    the spmd_types runtime needs: the recompute in backward reads the thread-local SPMD mesh (CP / TP groups, the SP
    flag) (distributed/utils.py init_distributed)"""
    from torchtitan.config.configs import CommConfig
    from torchtitan.distributed import utils as dist_utils
    comm = CommConfig()
    dist_utils.configure_nccl_for_ulysses(model_config(a, parallelism(a, prefetch), seq), device_type="cuda",
                                          comm_backend=comm.backend)
    if a["impl"] == "tp_funcol" and a["cp"] > 1 and torch.cuda.nccl.version() < (2, 32, 3):
        os.environ["NCCL_GRAPH_REGISTER"] = "0"     # what configure_nccl_for_ulysses sets for every other Ulysses arm
    return dist_utils.init_distributed(comm, base_folder=tempfile.mkdtemp())


def construct(arm, seq, prefetch):
    """the arm's model on the meta device, parallelized (no storage)"""
    from torchtitan.config.configs import PrecisionConfig, TrainingConfig
    from torchtitan.distributed.activation_remat import FullActivationRematConfig
    from torchtitan.distributed.parallelism_context import DistributedTopology, ParallelismContext
    from torchtitan.tools import utils
    a = ARMS[arm]
    par = parallelism(a, prefetch)
    ctx = ParallelismContext.from_config(par, DistributedTopology(world_size=8), dump_folder=tempfile.mkdtemp())
    cfg = model_config(a, par, seq)
    prec = PrecisionConfig(dtype="bfloat16")
    with ctx.activate_spmd(), torch.device("meta"), utils.set_default_dtype(torch.bfloat16):
        model = cfg.build()
    model.tok_embeddings, model.norm, model.lm_head = None, None, None
    if a["impl"] == "simplefsdp":
        from torchtitan.experiments.graph_trainer.configs import GraphTrainerCompileConfig
        model = model.parallelize(parallelism_context=ctx, precision=prec,
                                  training=TrainingConfig(num_tokens_per_microbatch_per_dp_rank=seq),
                                  parallelism=par, compile_config=GraphTrainerCompileConfig(), activation_remat=None,
                                  dump_folder=tempfile.mkdtemp())
        FullActivationRematConfig().apply(model, block_container_fqns=["layers"])
    else:
        model = model.parallelize(parallelism_context=ctx, precision=prec, parallelism=par,
                                  local_compile=cfg.local_compile, activation_remat=FullActivationRematConfig(),
                                  dump_folder=tempfile.mkdtemp())
    return model, cfg, ctx


class _NoSpmd:
    @staticmethod
    def activate_spmd():
        import contextlib
        return contextlib.nullcontext()


def build(arm, seq, prefetch):
    a = ARMS[arm]
    if a["impl"] == "tp_funcol":
        from tp_model import TPFuncolLlama
        cfg = model_config(a, parallelism(a, prefetch), seq)
        return TPFuncolLlama(cfg, a["cp"], a["tp"], seq, dist.get_rank()), cfg, _NoSpmd()
    model, cfg, ctx = construct(arm, seq, prefetch)
    with ctx.activate_spmd():
        model.to_empty(device="cuda")
        model.init_weights(buffer_device=None)
    if a["impl"] == "fsdp2" and prefetch == "explicit":
        from torch.distributed.fsdp import FSDPModule
        layers = list(model.layers.values())
        assert list(model.layers) == [str(i) for i in range(len(layers))], list(model.layers)
        assert all(isinstance(m, FSDPModule) for m in layers), [type(m).__name__ for m in layers]
        for i in range(len(layers) - 1):
            layers[i].set_modules_to_forward_prefetch([layers[i + 1]])
        for i in range(1, len(layers)):
            layers[i].set_modules_to_backward_prefetch([layers[i - 1]])
    return model, cfg, ctx


def prefetch_chain(model):
    """per layer: the layers FSDP2 will prefetch in forward / backward (its state's prefetch lists)"""
    try:
        idx = {id(lay._get_fsdp_state()): int(k) for k, lay in model.layers.items()}
        return {k: dict(forward=[idx.get(id(s)) for s in lay._get_fsdp_state()._states_to_forward_prefetch],
                        backward=[idx.get(id(s)) for s in lay._get_fsdp_state()._states_to_backward_prefetch])
                for k, lay in model.layers.items()}
    except AttributeError as e:
        return f"unavailable: {e}"


def load_values(model):
    """every parameter's local block of its deterministic whole value"""
    from torch.distributed.tensor import DTensor
    from torch.distributed.tensor._utils import compute_local_shape_and_global_offset
    if hasattr(model, "named_shards"):                       # tp_model.TPFuncolLlama
        with torch.no_grad():
            for n, p in model.named_shards():
                p.copy_(model.local_block(n, full_value(n, model.spec[n][0])))
        torch.cuda.synchronize()
        return
    with torch.no_grad():
        for n, p in model.named_parameters():
            full = full_value(n, tuple(p.shape))
            if isinstance(p, DTensor):
                shape, off = compute_local_shape_and_global_offset(p.shape, p.device_mesh, p.placements)
                p.to_local().copy_(full[tuple(slice(o, o + k) for o, k in zip(off, shape))])
            else:
                p.copy_(full)
            del full
    torch.cuda.synchronize()


def main(out, arm, seq, action, reference, prefetch):
    rank, world = int(os.environ["RANK"]), int(os.environ["WORLD_SIZE"])
    torch.cuda.set_device(int(os.environ.get("LOCAL_RANK", rank)))
    a = ARMS[arm]
    init_like_trainer(a, seq, prefetch)
    import torch._inductor.config as icfg
    from torch._dynamo.utils import counters
    t0 = time.time()
    model, cfg, ctx = build(arm, seq, prefetch)
    if a["impl"] == "tp_funcol":               # what graph_trainer's apply_compile sets for the other I arms
        icfg.reorder_for_peak_memory = False
        torch._dynamo.config.capture_scalar_outputs = True
    if a["impl"] in ("simplefsdp", "tp_funcol"):   # after parallelize: graph_trainer's apply_compile set its defaults
        icfg.reorder_for_compute_comm_overlap = a["reorder"]
        if a["reorder"]:
            icfg.reorder_for_peak_memory = True
        if "simple_overlap" in a:
            icfg.aten_distributed_optimizations.enable_simple_overlap = a["simple_overlap"]
    load_values(model)
    tp, cp = a["tp"], a["cp"]
    n = seq // world                           # rank r: tokens [r n, (r + 1) n)
    x = activation("X0", seq)[rank * n:(rank + 1) * n].contiguous()
    dy = activation("dY", seq)[rank * n:(rank + 1) * n].contiguous()
    c, m = rank // tp, seq // cp               # this rank's CP shard: RoPE positions
    positions = torch.arange(c * m, (c + 1) * m, device="cuda")
    meta = None
    if a["impl"] != "tp_funcol":
        inner = cfg.layers[0].attention.inner_attention
        with ctx.activate_spmd():
            meta = {type(model.layers["0"].attention.inner_attention): inner.build_attention_metadata(
                torch.arange(seq, device="cuda"), max_context_length=seq)}
    fn = torch.compile(model, backend="inductor") if a["impl"] in ("simplefsdp", "tp_funcol") else model
    params = [p for p in model.parameters()]
    layer_ranges = {}
    in_fwd = [False]                           # the hooks act only in the forward pass, not in backward's recompute

    def layer_nvtx():
        """N1 (eager): per-layer NVTX start/end ranges, forward and backward (recompute + backward)"""
        nv = torch.cuda.nvtx
        for k, lay in enumerate(model.layers.values()):
            def pre(mod, args, k=k):
                if not in_fwd[0]:
                    return
                layer_ranges[("fwd", k)] = nv.range_start(f"L{k} fwd")
                x_in = args[0]
                if k > 0 and x_in.requires_grad:
                    x_in.register_hook(lambda g, k=k: (nv.range_end(layer_ranges.pop(("bwd", k))), g)[1])

            def post(mod, args, out, k=k):
                if not in_fwd[0]:
                    return
                nv.range_end(layer_ranges.pop(("fwd", k)))
                out.register_hook(lambda g, k=k: (layer_ranges.__setitem__(("bwd", k), nv.range_start(f"L{k} bwd")),
                                                  g)[1])
            lay.register_forward_pre_hook(pre)
            lay.register_forward_hook(post)

    def step(nvtx=False):
        for p in params:
            p.grad = None
        with ctx.activate_spmd():
            if nvtx:
                torch.cuda.nvtx.range_push("fwd")
            in_fwd[0] = True
            y = fn(x, positions, meta)
            in_fwd[0] = False
            if nvtx:
                torch.cuda.nvtx.range_pop()
                torch.cuda.nvtx.range_push("bwd")
            y.backward(dy)
            for key in [k for k in layer_ranges if k[0] == "bwd"]:      # layer 0: its input needs no gradient
                torch.cuda.nvtx.range_end(layer_ranges.pop(key))
            if nvtx:
                torch.cuda.nvtx.range_pop()
        return y

    y = step()
    torch.cuda.synchronize()
    tag = f"{arm}_{prefetch}" if a["impl"] == "fsdp2" and cp > 1 else arm
    row = dict(tag=tag, arm=arm, seq=seq, action=action, prefetch=prefetch if a["impl"] == "fsdp2" and cp > 1 else None,
               world=world, cp=cp, tp=tp, setup_s=time.time() - t0,
               attention=("varlen_attn" + (" + funcol Ulysses" if cp > 1 else "") if a["impl"] == "tp_funcol" else
                          type(model.layers["0"].attention.inner_attention).__qualname__),
               groups=model.groups() if a["impl"] == "tp_funcol" else None,
               prefetch_chain=prefetch_chain(model) if a["impl"] == "fsdp2" else None,
               flash_impl=torch.nn.attention.current_flash_attention_impl(),
               inductor=dict(reorder_for_compute_comm_overlap=icfg.reorder_for_compute_comm_overlap,
                             reorder_for_peak_memory=icfg.reorder_for_peak_memory,
                             enable_simple_overlap=icfg.aten_distributed_optimizations.enable_simple_overlap),
               resident_param_bytes_per_rank=sum((p.to_local() if hasattr(p, "to_local") else p).numel() * 2
                                                 for p in params),
               autograd_multithreading=torch._C._is_multithreading_enabled(),
               nccl_env={k: v for k, v in os.environ.items() if k.startswith(("NCCL_", "TORCH_NCCL", "TORCH_FR"))})
    if action == "gate":
        ref = torch.load(reference, mmap=True, weights_only=True)
        full_y = torch.empty((seq, DIM), dtype=y.dtype, device="cuda")
        dist.all_gather_into_tensor(full_y, y.contiguous())        # rank order = token order
        errs = {"X4": rel_error(full_y.cpu(), ref["out"]) if rank == 0 else None}
        if hasattr(model, "named_shards"):     # tp_model: each stored block vs its block of the reference, summed
            for nm, p in model.named_shards():
                d = torch.zeros(2, dtype=torch.float64, device="cuda")
                if model.owner(nm):
                    r = model.local_block(nm, ref["grads"][nm]).double().cuda()
                    d[0], d[1] = (p.grad.double() - r).pow(2).sum(), r.pow(2).sum()
                dist.all_reduce(d)
                errs[nm] = float(d[0].sqrt() / d[1].sqrt())
        for nm, p in ([] if hasattr(model, "named_shards") else model.named_parameters()):
            g = p.grad.full_tensor() if hasattr(p.grad, "full_tensor") else p.grad
            if rank == 0:
                errs[nm] = rel_error(g.float().cpu(), ref["grads"][nm])
            del g
        row.update(rel_err=errs)
    elif action == "time":
        from autokernel.runtime.harness import time_graph
        torch.cuda.reset_peak_memory_stats()
        samples = []

        class _Step:
            plan = type("P", (), {"pred_us": None})()

            def replay(self):
                step()
        row["timing"] = time_graph(_Step(), n_replays=10, trials=7, warm=5, samples=samples)
        row["timing"]["samples_ms"] = samples
        mem = torch.tensor([torch.cuda.max_memory_allocated() / 2**30, torch.cuda.max_memory_reserved() / 2**30],
                           device="cuda")
        dist.all_reduce(mem, op=dist.ReduceOp.MAX)
        row.update(max_memory_allocated_GiB=float(mem[0]), max_memory_reserved_GiB=float(mem[1]))
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as prof:   # after the timing
            step()
            torch.cuda.synchronize()
        row["attention_kernels"] = sorted({e.name for e in prof.events()
                                           if e.device_type == torch.autograd.DeviceType.CUDA
                                           and any(w in e.name.lower() for w in ("flash", "fmha", "attention"))})
    elif action == "profile":
        if a["impl"] == "fsdp2":
            layer_nvtx()
        for _ in range(2):
            step()
        torch.cuda.synchronize()
        dist.barrier()
        torch.cuda.cudart().cudaProfilerStart()
        for k in range(3):
            torch.cuda.nvtx.range_push(f"step {k}")
            step(nvtx=True)
            torch.cuda.synchronize()
            torch.cuda.nvtx.range_pop()
        torch.cuda.cudart().cudaProfilerStop()
    if action in ("profile", "memsnap"):        # profile: the snapshot step runs after the captured range
        from torch.distributed.tensor import DTensor
        from torch.distributed.tensor._utils import compute_local_shape_and_global_offset
        unsharded = {}                          # per parameter: bytes after the data-parallel gather (TP shard kept)
        for nm, p in ([] if hasattr(model, "named_shards") else model.named_parameters()):
            if isinstance(p, DTensor):
                dims = [i for i, nme in enumerate(p.device_mesh.mesh_dim_names) if nme in ("tp",)]
                if dims:
                    sub = p.device_mesh[tuple(p.device_mesh.mesh_dim_names[i] for i in dims)]
                    shape, _ = compute_local_shape_and_global_offset(p.shape, sub, [p.placements[i] for i in dims])
                else:
                    shape = tuple(p.shape)
            else:
                shape = tuple(p.shape)
            unsharded[nm] = int(torch.Size(shape).numel()) * 2
        if hasattr(model, "named_shards"):
            unsharded = {nm: model.unsharded_bytes(nm) for nm in model.names}
        row["unsharded_param_bytes"] = unsharded
        step()
        torch.cuda.synchronize()
        torch.cuda.memory._record_memory_history(max_entries=1_000_000, stacks="all")
        step()
        torch.cuda.synchronize()
        torch.cuda.memory._dump_snapshot(os.path.join(os.path.dirname(os.path.abspath(out)),
                                                      f"memsnap_{tag}_{seq}_rank{rank}.pickle"))
        torch.cuda.memory._record_memory_history(enabled=None)
    row["graph_breaks"] = sum(counters["graph_break"].values())
    row["graph_break_reasons"] = {str(k): v for k, v in counters["graph_break"].items()}
    if rank == 0:
        print(json.dumps(row), flush=True)
        with open(out, "a") as f:
            f.write(json.dumps(row) + "\n")
    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--arm", required=True, choices=tuple(ARMS))
    ap.add_argument("--seq", type=int, required=True)
    ap.add_argument("--action", required=True, choices=("gate", "time", "profile", "memsnap"))
    ap.add_argument("--reference")
    ap.add_argument("--prefetch", default="explicit", choices=("implicit", "explicit"))
    a = ap.parse_args()
    main(a.out, a.arm, a.seq, a.action, a.reference, a.prefetch)
