"""Gate G1 for the general generator: every golden plan (flash attention plain / causal,
split-KV with the in-kernel merge, norm -> GEMM, gated MLP, a two-pass kernel, LoRA, a three-contraction chain) is
lowered to a tile program, emitted by codegen/general.py, compiled and run on one GPU; every output (statistics
included) is compared with the fp64 reference on the same bf16-rounded inputs.  Run twice: the split-KV arrival
counter must reset itself.
usage: python -m tests.gpu.test_engine [--big]"""
import argparse
import sys

import numpy as np  # noqa: E402
import torch  # noqa: E402

from autokernel.codegen.general import WarpKernel  # noqa: E402
from autokernel.kernel.lower_plan import lower_plan  # noqa: E402
from autokernel.kernel.refeval import rel_err  # noqa: E402
from autokernel.kernel.sim import reference  # noqa: E402
from tests.helpers.engine_cases import cases  # noqa: E402

TD = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}


def run_case(name, plan, tol, seed=0, stress=False):
    kg = plan.kg
    P = lower_plan(plan)
    k = WarpKernel(P)
    g = torch.Generator().manual_seed(seed)
    ins, env = {}, {}
    for n, bt in kg.inputs.items():
        shp = [kg.axes[a] for a in bt.axes]
        if bt.dtype in ("int32", "int64"):              # ids: labels in range of the vocab axis, vid = arange
            hi = kg.axes.get("v", 1024)
            x = torch.arange(shp[0], dtype=torch.int32) if n == "vid" else torch.randint(0, hi, shp, generator=g, dtype=torch.int32)
            ins[n] = x.cuda()
            env[n] = x.double().numpy()
            continue
        x = torch.randn(shp, generator=g)
        if stress and n in ("Q", "K"):
            x = x * 3.0
        x = x.to(TD.get(bt.dtype, torch.bfloat16))
        ins[n] = x.cuda()
        env[n] = x.double().numpy()
    ref = reference(kg, env)
    outs = {}
    for n in k.outputs:
        ref_n = ref[n]
        outs[n] = torch.full(ref_n.shape, float("nan"), dtype=TD.get(kg.dtypes.get(n, "bf16"), torch.bfloat16), device="cuda")
    worst = 0.0
    for rep in range(2):                     # twice: the split arrival counters reset themselves
        k(ins, outs)
        torch.cuda.synchronize()
        for n in k.outputs:
            e = rel_err(outs[n].double().cpu().numpy(), ref[n])
            worst = max(worst, e)
    ok = worst <= tol
    print(f"{name:14s} smem {k.em.smem:6d} grid {k.em.grid_units:5d}  rel {worst:.2e}  {'OK' if ok else 'FAIL'}", flush=True)
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--big", action="store_true")
    ap.add_argument("--tol", type=float, default=2e-2)
    ap.add_argument("--suite", default="all", help="golden | mirage (workloads/mirage_kernels.py: Mirage's six benchmarks) | all")
    args = ap.parse_args()
    bad = 0
    suite = {}
    if args.suite in ("golden", "all"):
        suite.update(cases(big=args.big))
    if args.suite in ("mirage", "all"):
        from autokernel.workloads.mirage_kernels import cases as mirage_cases
        suite.update({"mirage_" + n: plan for n, (kg, plan) in mirage_cases().items()})
    for name, plan in suite.items():
        try:
            bad += not run_case(name, plan, args.tol)
            if name.startswith("flash") or name == "split_kv":
                bad += not run_case(name + "/stress", plan, args.tol, seed=1, stress=True)
        except Exception as e:  # noqa: BLE001
            bad += 1
            print(f"{name:14s} ERROR {type(e).__name__}: {str(e)[:1500]}", flush=True)
    print("ALL OK" if bad == 0 else f"{bad} FAILED", flush=True)
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
