"""Gate G3 for a whole plan: the step is captured a second time with a random delay in front of every
communication-stream task (a host callback: no SM) and every generated kernel (a delay kernel) (the delay of each launch is a hash of a
device counter and the rank: it changes on every replay and skews the ranks against each other) and replayed N
times with the ERR word of every bounded in-kernel spin read every 25 replays; then, from the same snapshot of the
persistent buffers, one delay-injected replay must reproduce the outputs of the delay-free graph.  Used by
tools/run.py (--soak N) after the timed replays; the timed graph itself has no delays."""
from __future__ import annotations

import os

DELAY_SRC = r"""
#include <cuda_runtime.h>
__global__ void ak_soak_delay_k(unsigned int* ctr, int max_us, unsigned int salt) {
  unsigned int c = atomicAdd(ctr, 1u);
  unsigned int h = c * 2654435761u + salt * 40503u + 0x9e3779b9u;
  h ^= h >> 13; h *= 0x5bd1e995u; h ^= h >> 15;
  const unsigned long long ns = (unsigned long long)(h % (unsigned int)(max_us + 1)) * 1000ull;
  unsigned long long t0, t;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t0));
  do {
    __nanosleep(200);
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
  } while (t - t0 < ns);
}
extern "C" __attribute__((visibility("default"))) int ak_soak_delay(unsigned long long ctr, int max_us, unsigned int salt,
                                                                     unsigned long long st) {
  ak_soak_delay_k<<<1, 1, 0, reinterpret_cast<cudaStream_t>(st)>>>(reinterpret_cast<unsigned int*>(ctr), max_us, salt);
  return (int)cudaGetLastError();
}
// the same random delay as a host callback (a graph host node): delays a stream without occupying an SM -- in front
// of communication-stream work, which a persistent kernel spinning on every SM may be waiting for
#include <atomic>
#include <chrono>
#include <thread>
static std::atomic<unsigned int> ak_soak_host_ctr{0};
static void CUDART_CB ak_soak_host_delay_cb(void* arg) {
  const unsigned long long a = reinterpret_cast<unsigned long long>(arg);
  const unsigned int max_us = (unsigned int)(a & 0xffffu), salt = (unsigned int)(a >> 16);
  unsigned int h = ak_soak_host_ctr.fetch_add(1u) * 2654435761u + salt * 40503u + 0x9e3779b9u;
  h ^= h >> 13; h *= 0x5bd1e995u; h ^= h >> 15;
  std::this_thread::sleep_for(std::chrono::microseconds(h % (max_us + 1)));
}
extern "C" __attribute__((visibility("default"))) int ak_soak_host_delay(int max_us, unsigned int salt, unsigned long long st) {
  const unsigned long long a = ((unsigned long long)salt << 16) | (unsigned long long)(max_us & 0xffff);
  return (int)cudaLaunchHostFunc(reinterpret_cast<cudaStream_t>(st), ak_soak_host_delay_cb, reinterpret_cast<void*>(a));
}
"""


def _delay_lib():
    import ctypes

    from autokernel.codegen.build import compile_so
    from autokernel.codegen.locations import GEN
    os.makedirs(GEN, exist_ok=True)
    path = os.path.join(GEN, "ak_soak_delay.cu")
    if not os.path.exists(path) or open(path).read() != DELAY_SRC:
        open(path, "w").write(DELAY_SRC)
    L = ctypes.CDLL(compile_so(path))
    L.ak_soak_delay.argtypes = [ctypes.c_ulonglong, ctypes.c_int, ctypes.c_uint, ctypes.c_ulonglong]
    L.ak_soak_delay.restype = ctypes.c_int
    L.ak_soak_host_delay.argtypes = [ctypes.c_int, ctypes.c_uint, ctypes.c_ulonglong]
    L.ak_soak_host_delay.restype = ctypes.c_int
    return L


def soak(interp, ref, check, n=1000, max_delay_us=20, every=25, tol=1e-3):
    """returns dict(soak_iters, soak_ok, soak_err, soak_rel).  A training step updates its parameters and optimizer
    states in place, so the soak is judged against the same step without delays: the persistent buffers
    (parameters, states, inputs, Adam step counters) are snapshot; one replay of the timed (delay-free) graph from
    the snapshot gives the clean outputs; N delay-injected replays check the ERR word; from the snapshot again, one
    delay-injected replay must reproduce the clean outputs (every checked tensor, rel <= tol)."""
    import torch
    import torch.distributed as dist
    L = _delay_lib()
    ctr = torch.zeros(1, dtype=torch.int32, device=interp.device)
    salt = 1 + 7919 * interp.rank
    orig = interp.run_task
    override = interp.__dict__.get("run_task")

    def delay(host=False):
        stream = torch.cuda.current_stream().cuda_stream
        rc = (L.ak_soak_host_delay(max_delay_us, salt, stream) if host
              else L.ak_soak_delay(ctr.data_ptr(), max_delay_us, salt, stream))
        if rc != 0:
            raise RuntimeError(f"ak_soak_delay returned {rc}")

    def run_task(t):
        if t.stream == "comm" or t.kind in ("kernel", "steps"):
            # communication-stream work is delayed on the host: a delay kernel would need an SM that a persistent
            # kernel waiting for this very work may hold (an SM dependency the program itself does not have)
            delay(host=t.stream == "comm")
        if t.kind == "kernel" and "program" in t.args:
            # a persistent program: random delays also before every task inside it
            interp.prog_delay_ns = 1000 * max_delay_us
            try:
                return orig(t)
            finally:
                interp.prog_delay_ns = 0
        ex = getattr(interp, "serials", {}).get(t.id)
        if ex is not None:
            # Serial programs retain delays around transfers and work after lowering them to steps tasks.
            ex.delay = delay
            try:
                return orig(t)
            finally:
                ex.delay = None
        return orig(t)
    g_main = interp.graph
    snap = {b: x.clone() for b, x in interp.buf.items() if b.startswith(("P:", "S:", "I:"))}
    steps = {w: x.clone() for w, x in getattr(interp, "adam_steps", {}).items()}

    def restore():
        for b, x in snap.items():
            interp.buf[b].copy_(x)
        for w, x in steps.items():
            interp.adam_steps[w].copy_(x)
        torch.cuda.synchronize()
        dist.barrier()
    interp.run_task = run_task
    try:
        interp.capture()                                  # warm-up steps + capture, with the delays
        g_soak = interp.graph
    finally:
        # Restore the instance namespace: saving its bound method would retain the interpreter and CUDA graph
        # in a reference cycle, letting garbage collection destroy that graph during a later capture.
        if override is None:
            del interp.run_task
        else:
            interp.run_task = override
        interp.graph = g_main
    restore()
    g_main.replay()
    torch.cuda.synchronize()
    clean = {c["buffer"]: interp.buf[c["buffer"]].clone() for c in interp.plan.checks}
    restore()
    ok_err = True
    for r in range(max(1, n)):
        g_soak.replay()
        if r % every == every - 1 or r == n - 1:
            torch.cuda.synchronize()
            if interp.symm is not None and interp.symm.check_err():
                ok_err = False
                break
    restore()
    g_soak.replay()
    torch.cuda.synchronize()
    worst = 0.0
    from autokernel.runtime.norms import check_norms
    for b, x in clean.items():
        y = interp.buf[b]
        error, scale = check_norms(y.float(), x.float())
        worst = max(worst, error ** 0.5 / (scale ** 0.5 + 1e-30))
    t = torch.tensor([worst, 0.0 if ok_err else 1.0], device=interp.device)
    dist.all_reduce(t, op=dist.ReduceOp.MAX)
    worst, err = float(t[0]), bool(t[1] > 0)
    return dict(soak_iters=n, soak_err=err, soak_rel=worst, soak_ok=(not err) and worst <= tol)
