"""Decode attention (Llama-8B, B8 N8192, one GPU, full op) through the general engine at plan variants: the measured
time next to the kernel model's price -- which plan property the model misprices (1 GPU; AK_MACHINE=h100x8)."""
import itertools
import json
import os
import sys

os.environ.setdefault("AK_MACHINE", "h100x8")


def main():
    import torch

    from autokernel.kernel.cost import kernel_time
    from autokernel.kernel.kir import cta_tiling, derive, gpu_tiling
    from autokernel.kernel.lower_ops import lower
    from autokernel.mesh.ir import Tiling
    from autokernel.price import machine as PM
    from autokernel.runtime.interp import Interpreter
    from autokernel.search.boundary import Kappa, windows
    from autokernel.search.export import _codegen_record
    from autokernel.search.providers import general_codegen_spec
    from autokernel.tools.skeleton_parity import _run
    from autokernel.workloads.registry import workload
    import types
    m, _ = PM.load("h100x8")
    g, _ = workload(dict(kind="llama_decode", L=1, sizes=dict(B=8, N=8192, e=4096, h=32, kv=8, d=128, f=14336),
                         world=8, mesh=[8]))
    op = "attn_0"
    w = next(w for w in windows(g, max_ops=1) if w.ops == (op,))
    k = Kappa(w, {op: Tiling("mesh", op, ())}, {}, {})
    kg = lower(g, [op], k.tilings)
    torch.cuda.set_device(0)
    dev = torch.device("cuda", 0)

    class _Shim:
        def __init__(self):
            self.gen, self.rank, self.world, self.device, self.buf, self.symm = {}, 0, 1, dev, {}, None
            self.op_frags, self.ptabs, self.adam_steps, self.peer_buf, self.mc_ptr = {}, {}, {}, {}, {}

        def _input(self, bid, view=None):
            return self.buf[bid]

        def __getattr__(self, name):
            attr = getattr(Interpreter, name)
            return attr.__get__(self) if callable(attr) else attr
    shim = _Shim()
    out = open(sys.argv[1], "w") if len(sys.argv) > 1 else None
    for split, ser, persist, stages in itertools.product((4, 8), (64, 128), (False, True), (2, 3, 4)):
        try:
            grid = (("g", 1), ("b", 1), ("k", kg.axes["k"] // split))
            plan = derive(kg, gpu_tiling(kg.key, grid, (("k", ser),), spec=dict(persistent=persist, stages=stages)),
                          cta_tiling(kg.key, pattern="coop", consumer_wgs=1))
            e = types.SimpleNamespace(plan=plan, provider="gen", rename=None, kernel=None)
            kind, spec = general_codegen_spec(g, k, e)
            t, det = kernel_time(plan, m, "sm90", spec=spec)
            rels, us = _run(shim, torch, g, kg, _codegen_record(kg, w.ops, kind, spec), 0, 30, 3)
            row = dict(split=split, serial=ser, persistent=persist, stages=stages, pred_us=t * 1e6, meas_us=us,
                       ok=all(r <= 2 * rb + 1e-3 for r, rb in rels.values()), threads=spec.get("threads"),
                       smem=spec.get("smem"), grid=spec.get("grid"))
        except Exception as ex:  # noqa: BLE001
            row = dict(split=split, serial=ser, persistent=persist, stages=stages, error=f"{type(ex).__name__}: {str(ex)[:150]}")
        print(json.dumps(row), flush=True)
        if out:
            out.write(json.dumps(row) + "\n")


if __name__ == "__main__":
    main()
