"""MPK comparison: the per-token parts outside the decoder layers -- the lm_head GEMV
[B, E] x [E, V] (cuBLAS through torch, what the solver's library leaf runs) and the final RMSNorm -- timed by CUDA graph
replay.  usage: python -m autokernel.tools.time_lmhead --E 4096 --V 151936 [--B 1]"""
import argparse
import json

import torch


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--E", type=int, default=4096)
    ap.add_argument("--V", type=int, default=151936)
    ap.add_argument("--B", type=int, default=1)
    a = ap.parse_args()
    x = torch.randn(a.B, a.E, dtype=torch.bfloat16, device="cuda")
    g = torch.randn(a.E, dtype=torch.bfloat16, device="cuda")
    w = torch.randn(a.E, a.V, dtype=torch.bfloat16, device="cuda") / 64
    out = torch.empty(a.B, a.V, dtype=torch.bfloat16, device="cuda")

    def f():
        xn = torch.nn.functional.rms_norm(x, (a.E,), g, 1e-6)
        torch.matmul(xn, w, out=out)
        torch.argmax(out, dim=-1)
    for _ in range(3):
        f()
    torch.cuda.synchronize()
    gr = torch.cuda.CUDAGraph()
    with torch.cuda.graph(gr):
        f()
    for _ in range(10):
        gr.replay()
    s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    n = 200
    s.record()
    for _ in range(n):
        gr.replay()
    e.record()
    e.synchronize()
    print(json.dumps(dict(part="final_norm+lm_head+argmax", B=a.B, E=a.E, V=a.V, us=s.elapsed_time(e) / n * 1e3)), flush=True)


if __name__ == "__main__":
    main()
