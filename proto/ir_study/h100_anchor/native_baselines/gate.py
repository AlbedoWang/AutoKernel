"""P3 / P4 helpers shared by the native baselines (ulysses.py, titan.py) and the exporter: the relative error
execute.py uses, its CUDA-graph capture, the gathered-output gate, the kernels of one profiled forward, the
outer-CUDA-graph check, and the measurement (P4): runtime/harness.time_graph on the captured graph -- execute.py's
protocol: 3 warm replays, trials of n back-to-back replays, each trial the slowest rank, median and range -- or, for a
forward that does not capture, the same with CUDA events around eager forwards (5 warm-ups); and the nsys range of 5
graph replays (execute.py --profile's "graph replays")."""
import torch
import torch.distributed as dist

ATTN_WORDS = ("attn", "attention", "fmha", "flash", "cudnn", "sdpa", "softmax")
COMM_WORDS = ("symm_mem", "all_gather", "allgather", "reduce_scatter", "reducescatter", "all_to_all", "alltoall",
              "all_reduce", "allreduce", "nccl")


def rel_error(x, ref):
    """h100_anchor/execute.py's: relative Frobenius distance"""
    x, ref = x.float(), ref.float()
    return float((x - ref).norm() / (ref.norm() + 1e-30))


def capture(fn):
    """h100_anchor/execute.py's: one call of fn captured in a CUDA graph on a side stream"""
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    gr = torch.cuda.CUDAGraph()
    with torch.cuda.graph(gr, stream=s):
        fn()
    torch.cuda.current_stream().wait_stream(s)
    torch.cuda.synchronize()
    return gr


def gathered_error(y, ref, rank, world):
    """rel_error of the token-sharded outputs (rank r: rows [r T/world, (r+1) T/world) of [T, D]) gathered on rank 0 vs
    ref [T, D]; None on the other ranks"""
    y = y.reshape(-1, y.shape[-1]).contiguous()
    full = torch.empty((world * y.shape[0], y.shape[1]), dtype=y.dtype, device=y.device)
    dist.all_gather_into_tensor(full, y)
    return rel_error(full.cpu(), ref) if rank == 0 else None


def profiled_names(fwd):
    """one fwd() profiled on this rank (every rank calls it: the forward has collectives): {"attention_kernels": the
    CUDA kernels whose names look like attention, "comm_ops": the CPU ops and CUDA kernels whose names look like a
    collective or symmetric-memory op}"""
    from torch.profiler import ProfilerActivity, profile
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
        fwd()
        torch.cuda.synchronize()
    cuda = sorted({e.name for e in prof.events() if e.device_type.name == "CUDA"})
    every = sorted({e.name for e in prof.events()})
    return dict(attention_kernels=[k for k in cuda if any(w in k.lower() for w in ATTN_WORDS)],
                comm_ops=[k for k in every if any(w in k.lower() for w in COMM_WORDS)])


def graph_check(fwd, ref, rank, world):
    """(whether one fwd() (returning this rank's output shard) captures in an outer CUDA graph, its replay's gathered
    rel_error and every rank's outcome; the graph or None)"""
    holder, row, gr = {}, {}, None
    try:
        gr = capture(lambda: holder.update(y=fwd()))
        gr.replay()
        torch.cuda.synchronize()
        row.update(cuda_graph="captured", rel_err_graph=gathered_error(holder["y"], ref, rank, world))
    except Exception as e:                                           # noqa: BLE001 -- the outcome is the record
        row.update(cuda_graph="failed", cuda_graph_error=f"{type(e).__name__}: {str(e)[:600]}")
    flags = [None] * world
    dist.all_gather_object(flags, row["cuda_graph"])
    row["cuda_graph_per_rank"] = flags
    return row, (gr if all(f == "captured" for f in flags) else None)


class _Replay:
    """what runtime/harness.time_graph times: replay() and plan.pred_us (only read when n_replays is not given)"""

    def __init__(self, step):
        self.replay = step
        self.plan = type("P", (), {"pred_us": None})()


def measure(gr, fwd, replays=20, trials=7):
    """execute.py's protocol on the captured graph (runtime/harness.time_graph: 3 warm replays, `trials` trials of
    `replays` back-to-back replays, a trial's time the slowest rank's); without a graph, the same timing of eager
    fwd() calls between CUDA events after 5 warm-ups; with the per-trial samples and the peak memory of this rank"""
    from autokernel.runtime.harness import time_graph
    samples = []
    if gr is not None:
        res = time_graph(_Replay(gr.replay), n_replays=replays, trials=trials, warm=3, samples=samples)
        res["method"] = "cuda_graph"
    else:
        res = time_graph(_Replay(fwd), n_replays=replays, trials=trials, warm=5, samples=samples)
        res["method"] = "eager_cuda_events"
    res.update(samples_ms=samples, max_allocated_GiB=torch.cuda.max_memory_allocated() / 2**30)
    return res


def profile(gr, replays=5):
    """`replays` graph replays inside cudaProfilerStart / Stop and the NVTX range "graph replays" (as execute.py
    --profile), every rank"""
    torch.cuda.synchronize()
    dist.barrier()
    torch.cuda.cudart().cudaProfilerStart()
    torch.cuda.nvtx.range_push("graph replays")
    for _ in range(replays):
        gr.replay()
    torch.cuda.synchronize()
    torch.cuda.nvtx.range_pop()
    torch.cuda.cudart().cudaProfilerStop()
    dist.barrier()
