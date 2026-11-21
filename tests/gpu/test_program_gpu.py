"""Persistent programs of general-engine bodies -- two chained GEMMs, norm -> GEMM ->
activation, a decode chain with a split-KV body -- run as one kernel (static task lists and the queue scheduler) and
compared bit for bit with the same bodies launched one after the other; G3: many runs with a random delay before every
task (ERR word clean, results identical); the program's time next to the separate launches.
usage: python -m tests.gpu.test_program_gpu [--soak 200]"""
import argparse
from dataclasses import replace
import sys

import torch  # noqa: E402

from autokernel.codegen.general import WarpKernel  # noqa: E402
from autokernel.codegen.program import ProgramKernel  # noqa: E402
from autokernel.search.program import build_program, chain_edges  # noqa: E402
from tests.unit.test_program import _out_axes, decode_chain, norm_gemm_act, two_gemms  # noqa: E402


def buffers(bodies, seed=0):
    g = torch.Generator().manual_seed(seed)
    produced = {t for b in bodies for t in b.outputs}
    buf = {}
    for b in bodies:
        for t, bt in b.P.kg.inputs.items():
            if t not in produced and t not in buf:
                buf[t] = torch.randn([b.P.kg.axes[a] for a in bt.axes], generator=g).to(torch.bfloat16).cuda()
        for t in b.outputs:
            buf.setdefault(t, torch.full([b.P.kg.axes[a] for a in _out_axes(b, t)], float("nan"), dtype=torch.bfloat16, device="cuda"))
    return buf


def run_case(name, bodies, nprog, soak, persistent=False):
    prog, _ = build_program(bodies, chain_edges(bodies), nprog)
    pk = ProgramKernel(prog)
    # sequential reference: each body as its own kernel
    seq = buffers(bodies)
    ks = [WarpKernel(replace(b.P, persistent=persistent)) for b in bodies]
    for k, b in zip(ks, bodies):
        k({t: seq[t] for t in b.inputs}, {t: seq[t] for t in b.outputs})
    torch.cuda.synchronize()
    err = torch.zeros(1, dtype=torch.int32, device="cuda")
    res = {}
    for sched in ("static", "queue"):
        buf = buffers(bodies)
        pk.bind([({t: buf[t] for t in b.inputs}, {t: buf[t] for t in b.outputs}, {}, {}) for b in bodies], "cuda", err.data_ptr())
        pk(err=err.data_ptr(), sched=sched)
        torch.cuda.synchronize()
        same = all(torch.equal(buf[t], seq[t]) for b in bodies for t in b.outputs)
        for r in range(soak):                       # G3: random delays before every task
            for b in bodies:
                for t in b.outputs:
                    buf[t].fill_(float("nan"))
            pk(err=err.data_ptr(), sched=sched, delay_ns=20000)
        torch.cuda.synchronize()
        same_soak = all(torch.equal(buf[t], seq[t]) for b in bodies for t in b.outputs)
        res[sched] = (same, same_soak)
    clean = err.item() == 0
    # time: program vs separate launches (no delays)
    def tm(fn, n=50):
        for _ in range(5):
            fn()
        torch.cuda.synchronize()
        a, b_ = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record()
        for _ in range(n):
            fn()
        b_.record()
        b_.synchronize()
        return a.elapsed_time(b_) / n * 1e3
    t_prog = tm(lambda: pk(err=err.data_ptr(), sched="static"))
    t_seq = tm(lambda: [k({t: seq[t] for t in b.inputs}, {t: seq[t] for t in b.outputs}) for k, b in zip(ks, bodies)])
    ok = all(a and s for a, s in res.values()) and clean
    print(f"{name:14s} tasks {len(prog.tasks):4d} events {prog.n_events:3d} grid {len(prog.lists):3d}  static {res['static']} "
          f"queue {res['queue']}  G3 x{soak} {'clean' if clean else 'ERR'}  program {t_prog:.1f} us vs separate {t_seq:.1f} us  "
          f"{'OK' if ok else 'FAIL'}", flush=True)
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--soak", type=int, default=200)
    args = ap.parse_args()
    bad = 0
    for name, f, kw in (("two_gemms", two_gemms, dict(M=512, K=256, N=256, N2=128)),
                        ("norm_gemm_act", norm_gemm_act, dict(M=256, E=512, N=256)),
                        ("decode_chain", decode_chain, dict(g=8, s=4, d=32, k=2048, e=128))):
        for persistent in (False, True):
            label = name + ("/persistent" if persistent else "")
            try:
                bad += not run_case(label, f(**kw), nprog=132, soak=args.soak, persistent=persistent)
            except Exception as e:  # noqa: BLE001
                bad += 1
                print(f"{label:14s} ERROR {type(e).__name__}: {str(e)[:2000]}", flush=True)
    print("ALL OK" if bad == 0 else f"{bad} FAILED", flush=True)
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
