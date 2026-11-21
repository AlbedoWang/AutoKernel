"""Diagnose test_program_gpu's decode_chain first-run mismatch: run the persistent program on fresh inputs every trial
(a different seed each time, outputs poisoned with NaN) and compare with the separate launches on the same inputs;
print which tensor differs and by how much (bf16 rounding vs garbage).
usage: CUDA_VISIBLE_DEVICES=7 python -m tests.gpu.diag_program_decode [--trials 6]"""
import argparse

import torch

from autokernel.codegen.general import WarpKernel
from autokernel.codegen.program import ProgramKernel
from autokernel.search.program import build_program, chain_edges
from tests.gpu.test_program_gpu import buffers
from tests.unit.test_program import decode_chain


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--trials", type=int, default=6)
    args = ap.parse_args()
    bodies = decode_chain(g=8, s=4, d=32, k=2048, e=128)
    prog, _ = build_program(bodies, chain_edges(bodies), 132)
    pk = ProgramKernel(prog)
    ks = [WarpKernel(b.P) for b in bodies]
    err = torch.zeros(1, dtype=torch.int32, device="cuda")
    for sched in ("static", "queue"):
        for trial in range(args.trials):
            seq = buffers(bodies, seed=100 + trial)
            for k, b in zip(ks, bodies):
                k({t: seq[t] for t in b.inputs}, {t: seq[t] for t in b.outputs})
            buf = buffers(bodies, seed=100 + trial)
            pk.bind([({t: buf[t] for t in b.inputs}, {t: buf[t] for t in b.outputs}, {}, {}) for b in bodies], "cuda", err.data_ptr())
            pk(err=err.data_ptr(), sched=sched)
            torch.cuda.synchronize()
            rows = []
            for b in bodies:
                for t in b.outputs:
                    x, y = buf[t].float(), seq[t].float()
                    d = (x - y).abs()
                    rows.append(f"{t}: equal {torch.equal(buf[t], seq[t])} nan {int(torch.isnan(x).sum())} "
                                f"maxdiff {float(d[torch.isfinite(d)].max()) if torch.isfinite(d).any() else float('nan'):.3e} "
                                f"ndiff {int((d > 0).sum())}/{d.numel()}")
            print(f"{sched} trial {trial}: " + " | ".join(rows), flush=True)
    print("err", err.item())


if __name__ == "__main__":
    main()
