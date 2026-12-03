"""Lamport exchange round latency on an NVSwitch node: machine syncs lamport_exchange and lamport_exchange_full_sm.

What it measures: one round of the one-round 16-byte-vector Lamport all-reduce of a bf16 partial (lamport.cu: every
rank plain-stores its shard into every peer's receive slot, the payload doubling as the arrival flag via the -0.0
sentinel; readers poll until every peer's vector changed, re-arm the slot two launches ahead, reduce; the slot rotates
over 3 buffers by a per-CTA launch counter).  One launch is one round.  Receive buffers are torch symmetric memory.
A point is (CTAs, threads per CTA, 16-byte vectors per CTA = workers); the rank's partial is CTAs x workers x 16 bytes.

How: a CUDA graph of --rounds back-to-back launches, replayed once to align the ranks (every round couples them), then
once more between two CUDA events; per-launch time = elapsed / rounds.  The same kernel with W=1 (no peers: own load,
sum, store, counter) is the control, timed the same way in the same trial.  Every trial's time is the slowest rank's;
a point reports the median over --trials trials.  exchange = exchange arm - control arm (both hardware measurements).
After timing, the exchange output must equal the rank-order fp32 sum of all ranks' partials (bitwise, bf16) and no
poll may have hit its bound.

Fit (consumer price/steps.py hook_time: handshake += lamport_exchange + active_fraction * lamport_exchange_full_sm,
active_fraction = CTAs / SMs): least squares, nonnegative, of exchange_us = a + b * CTAs / SMs on the latency-floor
family (one worker per CTA: 16 bytes per CTA per peer), one CTA count held out.  No AK price is evaluated or
subtracted.  Also reported, unfitted: the full-CTA family (128 workers) and the decode payloads (64 / 128 KiB).

usage (NVSwitch node only: the kernel spins on peer stores):
  torchrun --nproc_per_node=8 lamport.py --out raw.jsonl [--nvcc PATH] [--build DIR]
  python lamport.py --fit raw.jsonl           # refit from saved rows"""
import argparse
import ctypes
import hashlib
import json
import os
import random
import statistics
import subprocess

FLAGS = ["-std=c++17", "-O3", "-DNDEBUG", "-arch=sm_90a", "-Xcompiler=-fPIC", "-shared"]
CTAS = (1, 2, 4, 8, 16, 32, 48, 64, 96, 128, 132)
HOLDOUT = 64


def points():
    """(family, ctas, threads, vectors per CTA)"""
    pts = [("floor", c, 128, 1) for c in CTAS] + [("full_cta", c, 128, 128) for c in CTAS]
    # decode partials: 64 KiB (Llama-3-8B B8 hidden 4096 bf16) and 128 KiB, one round at other geometries
    pts += [("decode", c, t, v) for c, t, v in ((64, 128, 64), (128, 128, 32), (8, 512, 512), (16, 512, 256),
                                                (128, 128, 64), (16, 512, 512), (32, 512, 256))]
    pts += [("workers", c, t, v) for c, t, v in ((32, 128, 8), (32, 128, 32), (132, 128, 8), (132, 128, 32),
                                                 (132, 512, 512))]
    random.Random(29).shuffle(pts)
    return pts


def build(src, out_dir, nvcc, rank, dist):
    text = open(src).read()
    so = os.path.join(out_dir, "lamport_" + hashlib.sha1((text + " ".join(FLAGS)).encode()).hexdigest()[:12] + ".so")
    if rank == 0 and not os.path.exists(so):
        os.makedirs(out_dir, exist_ok=True)
        subprocess.run([nvcc, src, "-o", so] + FLAGS, check=True)
    dist.barrier()
    lib = ctypes.CDLL(so)
    lib.lam_launch.argtypes = [ctypes.c_ulonglong] * 3 + [ctypes.POINTER(ctypes.c_ulonglong)] + \
        [ctypes.c_ulonglong] * 2 + [ctypes.c_longlong] + [ctypes.c_int] * 5 + [ctypes.c_ulonglong]
    lib.lam_launch.restype = ctypes.c_int
    return lib, so


def run(args):
    import torch
    import torch.distributed as dist
    import torch.distributed._symmetric_memory as symm_mem

    rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(rank)
    dist.init_process_group("nccl", device_id=torch.device("cuda", rank))
    W = dist.get_world_size()
    lib, so = build(os.path.join(os.path.dirname(os.path.abspath(__file__)), "lamport.cu"), args.build, args.nvcc,
                    rank, dist)
    sms = torch.cuda.get_device_properties(rank).multi_processor_count
    pts = points()
    nmax = max(c * v * 8 for _, c, _, v in pts)
    box = symm_mem.empty(3 * W * nmax, dtype=torch.bfloat16, device="cuda")
    h = symm_mem.rendezvous(box, dist.group.WORLD.group_name)
    off = box.data_ptr() - h.buffer_ptrs[rank]
    peers = (ctypes.c_ulonglong * 8)(*[p + off for p in h.buffer_ptrs])
    parts = [(torch.randn(nmax, generator=torch.Generator().manual_seed(50 + j)) * 0.3).to(torch.bfloat16)
             for j in range(W)]
    expected = sum(p.float() for p in parts).to(device="cuda", dtype=torch.bfloat16)
    own = parts[rank].to("cuda")
    out_x, out_c = torch.empty_like(own), torch.empty_like(own)
    epoch = torch.zeros(max(CTAS), dtype=torch.int32, device="cuda")
    err = torch.zeros(1, dtype=torch.int32, device="cuda")
    ctl_peers = (ctypes.c_ulonglong * 8)(box.data_ptr())
    rows = []
    for order, (family, ctas, threads, vpc) in enumerate(pts):
        n = ctas * vpc * 8
        box.view(torch.int16)[:3 * W * n].fill_(-32768)
        epoch.zero_()
        torch.cuda.synchronize()
        dist.barrier()

        def launcher(world, out, ptrs):
            def launch():
                rc = lib.lam_launch(own.data_ptr(), out.data_ptr(), box.data_ptr(), ptrs, epoch.data_ptr(),
                                    err.data_ptr(), n, rank if world > 1 else 0, world, vpc, ctas, threads,
                                    torch.cuda.current_stream().cuda_stream)
                assert rc == 0, rc
            return launch
        graphs = {}
        for arm, launch in (("exchange", launcher(W, out_x, peers)), ("control", launcher(1, out_c, ctl_peers))):
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                for _ in range(args.rounds):
                    launch()
            graphs[arm] = g
        samples = {arm: [] for arm in graphs}
        for _ in range(args.trials):
            for arm, g in graphs.items():
                dist.barrier()
                a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                g.replay()
                a.record()
                g.replay()
                b.record()
                b.synchronize()
                samples[arm].append(a.elapsed_time(b) * 1e3 / args.rounds)
        torch.cuda.synchronize()
        bad = torch.tensor([int(not torch.equal(out_x[:n], expected[:n])), int(not torch.equal(out_c[:n], own[:n])),
                            int(err.item() != 0)], device="cuda", dtype=torch.int32)
        dist.all_reduce(bad, op=dist.ReduceOp.MAX)
        if bad.any():
            raise SystemExit(f"check failed at {(family, ctas, threads, vpc)}: exchange/control/err = {bad.tolist()}")
        row = dict(order=order, family=family, ctas=ctas, threads=threads, workers=vpc, ranks=W, sms=sms,
                   bytes_per_peer=n * 2, rounds_per_graph=args.rounds, trials=args.trials, match=True)
        for arm, s in samples.items():
            x = torch.tensor(s, device="cuda", dtype=torch.float64)
            every = torch.empty(W, len(s), device="cuda", dtype=torch.float64)
            dist.all_gather_into_tensor(every, x)
            slow = every.max(0).values.tolist()
            q = statistics.quantiles(slow, n=10)
            row[arm] = dict(us=statistics.median(slow), p10=q[0], p90=q[-1], slowest_trials_us=slow,
                            rank_median_us=[statistics.median(r) for r in every.tolist()])
        row["exchange_us"] = row["exchange"]["us"] - row["control"]["us"]
        rows.append(row)
        if rank == 0:
            print(json.dumps({k: v for k, v in row.items() if k not in ("exchange", "control")} |
                             {"exchange_arm_us": row["exchange"]["us"], "control_arm_us": row["control"]["us"]}),
                  flush=True)
        del graphs
        dist.barrier()
    if rank == 0:
        meta = dict(torch=torch.__version__, cuda=torch.version.cuda, device=torch.cuda.get_device_name(rank),
                    so=so, nvcc_flags=FLAGS,
                    nvcc=subprocess.run([args.nvcc, "--version"], capture_output=True, text=True).stdout.strip())
        with open(args.out, "w") as f:
            f.write(json.dumps(dict(meta=meta)) + "\n")
            for r in rows:
                f.write(json.dumps(r) + "\n")
        print(json.dumps(fit(rows)), flush=True)
    dist.destroy_process_group()


def nonneg_line(pts):
    """least-squares a + b x with a, b >= 0 (else the better single-constant fit)"""
    n = len(pts)
    sx, sy = sum(x for x, _ in pts), sum(y for _, y in pts)
    sxx, sxy = sum(x * x for x, _ in pts), sum(x * y for x, y in pts)
    cands = [(max(0.0, sy / n), 0.0), (0.0, max(0.0, sxy / sxx))]
    det = n * sxx - sx * sx
    if det:
        b = (n * sxy - sx * sy) / det
        a = (sy - b * sx) / n
        if a >= 0 and b >= 0:
            cands.append((a, b))
    return min(cands, key=lambda p: sum((p[0] + p[1] * x - y) ** 2 for x, y in pts))


def fit(rows, family="floor"):
    sel = [r for r in rows if r["family"] == family]
    train = [(r["ctas"] / r["sms"], r["exchange_us"]) for r in sel if r["ctas"] != HOLDOUT]
    a, b = nonneg_line(train)
    resid = [dict(ctas=r["ctas"], holdout=r["ctas"] == HOLDOUT, exchange_us=r["exchange_us"],
                  fitted_us=a + b * r["ctas"] / r["sms"]) for r in sorted(sel, key=lambda r: r["ctas"])]
    return dict(family=family, lamport_exchange_us=a, lamport_exchange_full_sm_us=b, train_points=len(train),
                points=resid)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="lamport_raw.jsonl")
    ap.add_argument("--fit", help="refit saved rows (no GPU)")
    ap.add_argument("--nvcc", default="nvcc")
    ap.add_argument("--build", default=os.path.join(os.getcwd(), "build"))
    ap.add_argument("--rounds", type=int, default=20)
    ap.add_argument("--trials", type=int, default=50)
    args = ap.parse_args()
    if args.fit:
        rows = [json.loads(line) for line in open(args.fit) if '"family"' in line]
        for family in ("floor", "full_cta"):
            print(json.dumps(fit(rows, family)))
        return
    run(args)


if __name__ == "__main__":
    main()
