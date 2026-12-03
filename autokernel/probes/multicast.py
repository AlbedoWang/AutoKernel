"""NVLink multicast movers on an NVSwitch node: machine movers mc_reduce / mc_store (tables + curves) and the
contiguous-run threshold MC_RUN of price/steps.py.

What it measures (multicast.cu, the multimem instructions of the general engine's movers):
  mc_reduce(n)  every rank reduce-loads n bytes through the multicast address (multimem.ld_reduce ... acc::f32
                bf16x2: the switch sums every rank's copy) into a local buffer
  mc_store(n)   every rank stores its own n-byte block of a W*n-byte symmetric tensor through the multicast address
                into every rank's copy (multimem.st)
  for n = 4 KiB .. 256 MiB; grid min(4 * SMs, ceil(n / 8 KiB)) x 512 threads, one 16-byte vector per thread-iteration.
  run sweep: the same bytes visited in column tiles `run` bytes wide of a [rows, pitch] tensor (multicast.cu *_run),
  run = 16 B .. pitch, for two tensors: 128 x 16 KiB (bf16 M128 x H8192) and 8 x 8 KiB (bf16 B8 x H4096).
  torch's one-shot multimem all-reduce is timed too, for reference only.
Multicast objects come from torch symmetric memory (rendezvous().multicast_ptr).  Outputs are checked: the reduce
against an NCCL fp32 all-reduce (bf16 rounding tolerance), the store against an all-gather (bitwise).

How (same as the former tools/profile_movers.py --mover mc): each launch issued --iters times inside one CUDA graph,
one replay per trial between CUDA events, per-launch time = elapsed / iters; a rank's time is its median over --trials
trials; the reported time is the slowest rank's.
Outputs: the tables {"mc_reduce": [[bytes, s], ...], "mc_store": [...]}, the curves (peak = max bytes / s,
latency = min s, p = 3: what --write produced), the run sweep and a one-constant fit of MC_RUN under the consumer's
rule (price/steps.py hook_time: bytes *= max(1, MC_RUN / run), then the mover table) against this probe's own tables,
each run's time taken relative to the same run kernel in contiguous order.

usage (NVSwitch node with NVLS):
  torchrun --nproc_per_node=8 multicast.py --out raw.json [--nvcc PATH] [--build DIR]
  python multicast.py --fit raw.json          # refit MC_RUN from saved results"""
import argparse
import ctypes
import hashlib
import json
import math
import os
import statistics
import subprocess

FLAGS = ["-std=c++17", "-O3", "-DNDEBUG", "-arch=sm_90a", "-Xcompiler=-fPIC", "-shared"]
SIZES = [1 << k for k in range(12, 29)]          # 4 KiB .. 256 MiB
RUN_SHAPES = ((128, 16384), (8, 8192))           # (rows, pitch bytes)
BLOCK = 512


def build(src, out_dir, nvcc, rank, dist):
    text = open(src).read()
    so = os.path.join(out_dir, "multicast_" + hashlib.sha1((text + " ".join(FLAGS)).encode()).hexdigest()[:12] + ".so")
    if rank == 0 and not os.path.exists(so):
        os.makedirs(out_dir, exist_ok=True)
        subprocess.run([nvcc, src, "-o", so] + FLAGS, check=True)
    dist.barrier()
    lib = ctypes.CDLL(so)
    lib.mc_launch.argtypes = [ctypes.c_int, ctypes.c_ulonglong, ctypes.c_ulonglong] + [ctypes.c_longlong] * 3 + \
        [ctypes.c_int, ctypes.c_int, ctypes.c_ulonglong]
    lib.mc_launch.restype = ctypes.c_int
    return lib, so


def run(args):
    import torch
    import torch.distributed as dist
    import torch.distributed._symmetric_memory as symm_mem

    rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(rank)
    dist.init_process_group("nccl", device_id=torch.device("cuda", rank))
    W, gn = dist.get_world_size(), dist.group.WORLD.group_name
    lib, so = build(os.path.join(os.path.dirname(os.path.abspath(__file__)), "multicast.cu"), args.build, args.nvcc,
                    rank, dist)
    sms = torch.cuda.get_device_properties(rank).multi_processor_count

    def time_graph(fn):
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            for _ in range(3):
                fn()
        torch.cuda.current_stream().wait_stream(s)
        torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            for _ in range(args.iters):
                fn()
        out = []
        for _ in range(args.trials):
            dist.barrier()
            a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            a.record()
            g.replay()
            b.record()
            torch.cuda.synchronize()
            out.append(a.elapsed_time(b) * 1e-3 / args.iters)
        x = torch.tensor(out, device="cuda", dtype=torch.float64)
        every = torch.empty(W, len(out), device="cuda", dtype=torch.float64)
        dist.all_gather_into_tensor(every, x)
        medians = [statistics.median(r) for r in every.tolist()]
        return dict(s=max(medians), rank_median_s=medians, trials_s=every.tolist())

    def symm(nel):
        t = symm_mem.empty(nel, dtype=torch.bfloat16, device="cuda")
        h = symm_mem.rendezvous(t, gn)
        if not h.multicast_ptr:
            raise SystemExit("no NVLink multicast on this machine")
        return t, h.multicast_ptr + t.data_ptr() - h.buffer_ptrs[rank]

    def launcher(op, mc, local, n, run_bytes=0, pitch=0):
        n16 = n // 16
        grid = max(1, min(4 * sms, (n16 + BLOCK - 1) // BLOCK))

        def launch():
            rc = lib.mc_launch(op, mc, local.data_ptr(), n16, run_bytes, pitch, grid, BLOCK,
                               torch.cuda.current_stream().cuda_stream)
            assert rc == 0, rc
        return launch

    def check_reduce(x, out):
        ref = x.float()
        dist.all_reduce(ref)
        err = (out.float() - ref.to(torch.bfloat16).float()).abs().max()
        tol = 2 * (2.0 ** -7) * ref.abs().max()          # two bf16 ulps of the largest sum
        bad = torch.tensor([int(err > tol)], device="cuda")
        dist.all_reduce(bad, op=dist.ReduceOp.MAX)
        return not bad.item()

    def check_store(x2, src):
        every = torch.empty(W * src.numel(), dtype=src.dtype, device="cuda")
        dist.all_gather_into_tensor(every, src)
        torch.cuda.synchronize()
        dist.barrier()
        bad = torch.tensor([int(not torch.equal(x2, every))], device="cuda")
        dist.all_reduce(bad, op=dist.ReduceOp.MAX)
        return not bad.item()

    res = dict(mc_reduce=[], mc_store=[], torch_one_shot=[], runs=[], checks=[])
    for n in SIZES:
        el = n // 2
        x, mc = symm(el)
        x.normal_()
        out = torch.empty_like(x)
        t = time_graph(launcher(0, mc, out, n))
        res["mc_reduce"].append([n, t["s"]])
        res["checks"].append(dict(op="mc_reduce", bytes=n, ok=check_reduce(x, out)))
        res.setdefault("detail", []).append(dict(op="mc_reduce", bytes=n, **t))
        x2, mc2 = symm(el * W)
        x2.zero_()
        src = torch.randn(el, dtype=torch.bfloat16, device="cuda")
        torch.cuda.synchronize()
        dist.barrier()
        t = time_graph(launcher(1, mc2 + rank * n, src, n))
        res["mc_store"].append([n, t["s"]])
        res["checks"].append(dict(op="mc_store", bytes=n, ok=check_store(x2, src)))
        res["detail"].append(dict(op="mc_store", bytes=n, **t))
        t = time_graph(lambda: torch.ops.symm_mem.multimem_one_shot_all_reduce_out(x, "sum", gn, out))
        res["torch_one_shot"].append([n, t["s"]])
        del x, x2, out, src
    for rows, pitch in RUN_SHAPES:
        n, el = rows * pitch, rows * pitch // 2
        x, mc = symm(el)
        x.normal_()
        x2, mc2 = symm(el * W)
        src = torch.randn(el, dtype=torch.bfloat16, device="cuda")
        r = 16
        while r <= pitch:
            out = torch.zeros_like(x)
            t_red = time_graph(launcher(0, mc, out, n, r, pitch))
            ok_red = check_reduce(x, out)
            x2.zero_()
            torch.cuda.synchronize()
            dist.barrier()
            t_st = time_graph(launcher(1, mc2 + rank * n, src, n, r, pitch))
            ok_st = check_store(x2, src)
            res["runs"].append(dict(rows=rows, pitch=pitch, bytes=n, run=r, mc_reduce_s=t_red["s"],
                                    mc_store_s=t_st["s"], ok=ok_red and ok_st,
                                    mc_reduce_rank_median_s=t_red["rank_median_s"],
                                    mc_store_rank_median_s=t_st["rank_median_s"]))
            r *= 2
        del x, x2, src
    if rank == 0:
        if not all(c["ok"] for c in res["checks"]) or not all(r["ok"] for r in res["runs"]):
            print("CHECK FAILED", json.dumps([c for c in res["checks"] if not c["ok"]]), flush=True)
        res["meta"] = dict(torch=torch.__version__, cuda=torch.version.cuda, device=torch.cuda.get_device_name(rank),
                           sms=sms, world=W, iters=args.iters, trials=args.trials, block=BLOCK, so=so,
                           nvcc_flags=FLAGS,
                           nvcc=subprocess.run([args.nvcc, "--version"], capture_output=True, text=True).stdout.strip())
        res["fit"] = fit(res)
        with open(args.out, "w") as f:
            json.dump(res, f, indent=1)
        print(json.dumps(dict(mc_reduce=res["mc_reduce"], mc_store=res["mc_store"])), flush=True)
        print(json.dumps(dict(torch_one_shot=res["torch_one_shot"])), flush=True)
        print(json.dumps(res["fit"]), flush=True)
    dist.destroy_process_group()


def loglog(tab, x):
    """the consumer's table lookup (price/hw.py _loglog)"""
    if x <= tab[0][0] or len(tab) == 1:
        return tab[0][1]
    for (x0, y0), (x1, y1) in zip(tab, tab[1:]):
        if x <= x1:
            a = (math.log(x) - math.log(x0)) / (math.log(x1) - math.log(x0))
            return math.exp(math.log(y0) + a * (math.log(y1) - math.log(y0)))
    (x0, y0), (x1, y1) = tab[-2], tab[-1]
    return y1 + (x - x1) * (y1 - y0) / (x1 - x0)


def fit(res):
    """movers fragment (curve as --write derived it) and MC_RUN: the run threshold minimizing the squared log error of
    table(bytes * max(1, MC_RUN / run)) / table(bytes) against the measured time of each run relative to the same
    kernel's contiguous order (run == pitch: its index arithmetic cancels); both ops, both tensors, and per op"""
    movers = {name: dict(table=res[name], curve=dict(peak=max(n / t for n, t in res[name]),
                                                     latency=min(t for _, t in res[name]), p=3.0))
              for name in ("mc_reduce", "mc_store")}
    grid = [2 ** (k / 16) for k in range(4 * 16, 14 * 16 + 1)]       # 16 B .. 16 KiB
    ratios = []
    for r in res["runs"]:
        base = next(q for q in res["runs"] if q["rows"] == r["rows"] and q["run"] == q["pitch"])
        ratios.append(dict(rows=r["rows"], pitch=r["pitch"], bytes=r["bytes"], run=r["run"],
                           **{f"{op}_vs_contiguous": r[f"{op}_s"] / base[f"{op}_s"] for op in ("mc_reduce", "mc_store")}))

    def best(ops):
        obs = [(r["bytes"], r["run"], r[f"{op}_vs_contiguous"], res[op]) for r in ratios for op in ops]

        def err(m):
            return sum((math.log(loglog(tab, n * max(1.0, m / run)) / loglog(tab, n)) - math.log(x)) ** 2
                       for n, run, x, tab in obs)
        m = min(grid, key=err)
        return dict(mc_run=m, rms_log_err=math.sqrt(err(m) / len(obs)), points=len(obs))
    return dict(movers=movers, mc_run=dict(both=best(("mc_reduce", "mc_store")), mc_reduce=best(("mc_reduce",)),
                                          mc_store=best(("mc_store",))), run_ratios=ratios)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="multicast_raw.json")
    ap.add_argument("--fit", help="refit saved results (no GPU)")
    ap.add_argument("--nvcc", default="nvcc")
    ap.add_argument("--build", default=os.path.join(os.getcwd(), "build"))
    ap.add_argument("--iters", type=int, default=20)
    ap.add_argument("--trials", type=int, default=5)
    args = ap.parse_args()
    if args.fit:
        print(json.dumps(fit(json.load(open(args.fit))), indent=1))
        return
    run(args)


if __name__ == "__main__":
    main()
