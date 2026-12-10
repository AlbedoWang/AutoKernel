"""P3 numeric-gate helpers shared by the native baselines (ulysses.py, titan.py) and the exporter: the relative error
execute.py uses, its CUDA-graph capture, the gathered-output gate, the attention kernels of one profiled forward and
the outer-CUDA-graph check."""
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
    """whether one fwd() (returning this rank's output shard) captures in an outer CUDA graph, and its replay's
    gathered rel_error; every rank's outcome"""
    holder, row = {}, {}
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
    return row
