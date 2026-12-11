"""T0.3: NCCL + GEMM concurrency contention, library calls only (torch.mm on cuBLAS, NCCL collectives); no end-to-end
timing, nothing fitted.  torchrun --nproc_per_node=8, NVLS on (NCCL defaults plus execute.py's two settings,
autokernel.runtime.nccl_env.configure_nccl).

GEMMs (bf16, torch.mm(A[M,K], B[K,N], out=C)): M in {1024, 2048, 4096, 8192} x (N, K) in {(8192, 8192), (28672, 8192),
(8192, 28672), (7168, 8192), (8192, 7168)}, plus the dW shape (M 8192, N 28672, K 2048).
Collectives (bf16, the caller's comm stream; NCCL runs them on its internal stream, the comm stream waits for them):
all_gather_into_tensor and reduce_scatter_tensor, "per-rank total" = the full tensor of a rank (the all-gather's
output, the reduce-scatter's input; the other side is total / group size):
  group 8  the world:                                {64, 256, 512, 856} MiB
  group 4  FSDP4 x TP2 (TP inner): FSDP groups {0,2,4,6}, {1,3,5,7}, both running:        {64, 256, 428} MiB
  group 2  FSDP2 x TP4 (TP inner): FSDP groups {0,4}, {1,5}, {2,6}, {3,7}, all running:   {64, 256, 428} MiB
Every (collective config) x (GEMM shape), per rank, all ranks together:
  solo gemm   5 warm-ups, then 7 trials of 20 back-to-back GEMMs on the compute stream (CUDA events around the 20)
  solo comm   the same with the collective on the comm stream
  conc gemm   the measured 20 GEMMs inside a running collective stream: the comm stream runs `cover` collectives; the
              compute stream waits for an event recorded after the FIRST cover collective (so the measured GEMMs start
              while the collectives are in steady state), runs the 20 GEMMs; an event recorded on the comm stream
              before the LAST cover collective must come after the GEMMs' end event (checked with
              Event.elapsed_time >= 0 on the same device): the measured GEMMs lie fully inside the collectives'
              running window.  cover = ceil(1.5 x (20 GEMMs solo) / (one collective solo)) + 2; a trial that fails the
              check is redone with cover doubled (recorded)
  conc comm   symmetric: GEMMs cover, 20 collectives measured
Each trial starts after torch.cuda.synchronize() and dist.barrier().  A trial's time = the slowest rank's per-call
mean (max over ranks, as runtime/harness.time_graph).  alpha_gemm = t_gemm,conc / t_gemm,solo and alpha_comm =
t_comm,conc / t_comm,solo per trial (each concurrent trial over the median solo trial); the row reports the median and
p10 / p90 over the 7 trials, the cover counts, retries, and wall-clock (UTC) windows of each phase (for clocks.csv).
A collective's result is checked once per config (all-gather: each rank's slice holds its rank; reduce-scatter: the
group size); any exception is recorded in the row (and counted).
usage: torchrun --nproc_per_node=8 bench_alpha.py OUT.jsonl [--quick]   (--quick: 2 shapes x 2 configs, a smoke)"""
import datetime
import json
import math
import os
import statistics
import sys
import time

import torch
import torch.distributed as dist

MiB = 1 << 20
GEMMS = [(m, n, k) for m in (1024, 2048, 4096, 8192)
         for n, k in ((8192, 8192), (28672, 8192), (8192, 28672), (7168, 8192), (8192, 7168))] + [(8192, 28672, 2048)]
COMMS = [(op, 8, mb) for op in ("all_gather", "reduce_scatter") for mb in (64, 256, 512, 856)] + \
        [(op, g, mb) for op in ("all_gather", "reduce_scatter") for g in (4, 2) for mb in (64, 256, 428)]
WARM, TRIALS, REPS = 5, 7, 20


def now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def groups_of(size, world=8):
    """the FSDP groups of a 2-D mesh with TP inner: size 8 -> the world; 4 -> {0,2,4,6},{1,3,5,7}; 2 -> {0,4},..."""
    if size == world:
        return [list(range(world))]
    stride = world // size
    return [list(range(i, world, stride)) for i in range(stride)]


def slowest(x):
    t = torch.tensor([float(x)], device="cuda", dtype=torch.float64)
    dist.all_reduce(t, op=dist.ReduceOp.MAX)
    return t.item()


class Comm:
    def __init__(self, op, size, mb, pgs, rank):
        self.op, self.size = op, size
        self.members = next(g for g in groups_of(size) if rank in g)
        self.pg = pgs[size][groups_of(size).index(self.members)]
        n = mb * MiB // 2
        self.local = self.members.index(rank)
        if op == "all_gather":
            self.inp = torch.full((n // size,), float(self.local), device="cuda", dtype=torch.bfloat16)
            self.out = torch.empty(n, device="cuda", dtype=torch.bfloat16)
        else:
            self.inp = torch.ones(n, device="cuda", dtype=torch.bfloat16)
            self.out = torch.empty(n // size, device="cuda", dtype=torch.bfloat16)

    def __call__(self):
        if self.op == "all_gather":
            dist.all_gather_into_tensor(self.out, self.inp, group=self.pg)
        else:
            dist.reduce_scatter_tensor(self.out, self.inp, group=self.pg)

    def check(self):
        if self.op == "all_gather":
            n = self.inp.numel()
            want = torch.arange(self.size, device="cuda", dtype=torch.bfloat16).repeat_interleave(n)
            return bool(torch.equal(self.out, want))
        return bool((self.out == float(self.size)).all())


def run_solo(fn, stream):
    """5 warm-ups, then 7 trials of REPS calls on `stream`: per-call ms of the slowest rank per trial"""
    with torch.cuda.stream(stream):
        for _ in range(WARM):
            fn()
    torch.cuda.synchronize()
    out = []
    for _ in range(TRIALS):
        torch.cuda.synchronize()
        dist.barrier()
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        with torch.cuda.stream(stream):
            a.record()
            for _ in range(REPS):
                fn()
            b.record()
        b.synchronize()
        out.append(slowest(a.elapsed_time(b) / REPS))
    return out


def run_conc(measured, m_stream, cover, c_stream, cover_n):
    """7 trials of REPS `measured` calls inside `cover_n` running `cover` calls (see the module doc): (per-call ms of
    the slowest rank per trial, cover counts used, retries)"""
    times, covers, retries = [], [], 0
    for _ in range(TRIALS):
        n = cover_n
        while True:
            torch.cuda.synchronize()
            dist.barrier()
            ev = {k: torch.cuda.Event(enable_timing=True) for k in ("c0", "lead", "clast", "c1", "m0", "m1")}
            with torch.cuda.stream(c_stream):
                ev["c0"].record()
                cover()
                ev["lead"].record()
                for _ in range(n - 2):
                    cover()
                ev["clast"].record()
                cover()
                ev["c1"].record()
            with torch.cuda.stream(m_stream):
                m_stream.wait_event(ev["lead"])
                ev["m0"].record()
                for _ in range(REPS):
                    measured()
                ev["m1"].record()
            torch.cuda.synchronize()
            inside = ev["lead"].elapsed_time(ev["m0"]) >= 0 and ev["m1"].elapsed_time(ev["clast"]) >= 0
            ok = slowest(0.0 if inside else 1.0) == 0.0             # every rank's measured window inside its cover
            if ok:
                break
            n *= 2
            retries += 1
            if n > 64 * cover_n:
                raise RuntimeError(f"measured calls never fit inside the cover ({n} cover calls)")
        times.append(slowest(ev["m0"].elapsed_time(ev["m1"]) / REPS))
        covers.append(n)
    return times, covers, retries


def stats(xs):
    s = sorted(xs)
    return dict(median=statistics.median(s), p10=s[0] if len(s) < 10 else s[len(s) // 10],
                p90=s[-1] if len(s) < 10 else s[(9 * len(s)) // 10], trials=s)


def main(out_path, quick=False):
    rank, world = int(os.environ["RANK"]), int(os.environ["WORLD_SIZE"])
    torch.cuda.set_device(int(os.environ.get("LOCAL_RANK", rank)))
    from autokernel.runtime.nccl_env import configure_nccl
    configure_nccl()
    dist.init_process_group("nccl", device_id=torch.device("cuda", torch.cuda.current_device()))
    pgs = {8: [None]}
    for size in (4, 2):
        pgs[size] = [dist.new_group(ranks=g) for g in groups_of(size)]
    comp, comm_s = torch.cuda.Stream(), torch.cuda.Stream()
    gemms, comms = (GEMMS[:1] + GEMMS[-1:], [COMMS[0], COMMS[-1]]) if quick else (GEMMS, COMMS)
    errors = 0
    f = open(out_path, "a") if rank == 0 else None
    for op, size, mb in comms:
        try:
            comm = Comm(op, size, mb, pgs, rank)
            comm()
            torch.cuda.synchronize()
            ok = slowest(0.0 if comm.check() else 1.0) == 0.0
        except Exception as e:  # noqa: BLE001
            errors += 1
            if rank == 0:
                err = dict(comm_op=op, group_size=size, comm_MiB=mb, error=f"{type(e).__name__}: {e}")
                f.write(json.dumps(err) + "\n")
            continue
        for m, n, k in gemms:
            row = dict(comm_op=op, group_size=size, groups=groups_of(size), comm_MiB=mb, gemm=[m, n, k],
                       comm_result_ok=ok, warm=WARM, trials=TRIALS, reps=REPS)
            try:
                a = torch.randn(m, k, device="cuda", dtype=torch.bfloat16)
                b = torch.randn(k, n, device="cuda", dtype=torch.bfloat16)
                c = torch.empty(m, n, device="cuda", dtype=torch.bfloat16)

                def gemm(a=a, b=b, c=c):
                    torch.mm(a, b, out=c)
                w = {"gemm_solo": [now()]}
                gs = run_solo(gemm, comp)
                w["gemm_solo"].append(now())
                w["comm_solo"] = [now()]
                cs = run_solo(comm, comm_s)
                w["comm_solo"].append(now())
                g_med, c_med = statistics.median(gs), statistics.median(cs)
                cover_c = math.ceil(1.5 * REPS * g_med / c_med) + 2
                cover_g = math.ceil(1.5 * REPS * c_med / g_med) + 2
                w["gemm_conc"] = [now()]
                gc, gcov, gret = run_conc(gemm, comp, comm, comm_s, cover_c)
                w["gemm_conc"].append(now())
                w["comm_conc"] = [now()]
                cc, ccov, cret = run_conc(comm, comm_s, gemm, comp, cover_g)
                w["comm_conc"].append(now())
                row.update(t_gemm_solo_ms=stats(gs), t_comm_solo_ms=stats(cs), t_gemm_conc_ms=stats(gc),
                           t_comm_conc_ms=stats(cc), alpha_gemm=stats([x / g_med for x in gc]),
                           alpha_comm=stats([x / c_med for x in cc]), cover_collectives=gcov, cover_gemms=ccov,
                           retries=dict(gemm_conc=gret, comm_conc=cret), windows_utc=w,
                           gemm_tflops_solo=2 * m * n * k / (g_med * 1e-3) / 1e12,
                           comm_busbw_GBps_solo=(mb * MiB * (size - 1) / size) / (c_med * 1e-3) / 1e9)
                del a, b, c
            except Exception as e:  # noqa: BLE001  (counted and kept)
                errors += 1
                row["error"] = f"{type(e).__name__}: {str(e)[:300]}"
            if rank == 0:
                f.write(json.dumps(row) + "\n")
                f.flush()
                if "alpha_gemm" in row:
                    print(f"{op} g{size} {mb} MiB x gemm {m}x{n}x{k}: alpha_gemm {row['alpha_gemm']['median']:.3f} "
                          f"alpha_comm {row['alpha_comm']['median']:.3f} (solo gemm "
                          f"{row['t_gemm_solo_ms']['median']:.3f} ms, comm {row['t_comm_solo_ms']['median']:.3f} ms; "
                          f"retries {row['retries']})", flush=True)
                else:
                    print(f"{op} g{size} {mb} MiB x gemm {m}x{n}x{k}: ERROR {row.get('error')}", flush=True)
            torch.cuda.empty_cache()
        del comm
        torch.cuda.empty_cache()
    if rank == 0:
        print(f"done: errors {errors}", flush=True)
        f.close()
    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main(sys.argv[1], "--quick" in sys.argv[2:])
