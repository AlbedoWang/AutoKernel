"""PLAN_redesign §5.2, skeleton retirement step 3 (1 GPU): on each skeleton's shape grid, the plan the skeleton search
selects is emitted twice -- by the hand-written skeleton and by the general engine (the KProg emitter, codegen/general.py)
-- and both kernels run on the same inputs: each is checked against the fp64 evaluation of the window's kernel graph
(G1 tolerance) and timed (CUDA events, median).  A general / skeleton time ratio above --tol is a missing placement
or tile in the IR (§5.2), not a tuning target.

usage: CUDA_VISIBLE_DEVICES=0 AK_MACHINE=h100x8 python -m autokernel.tools.skeleton_parity --out parity.jsonl
       [--only gemm,skinny,decode,ew] [--iters 50]"""
import argparse
import json
import os
import statistics
import sys
import time
from types import SimpleNamespace

os.environ.setdefault("AK_MACHINE", "h100x8")

# skeleton -> [(workload, the op)]: single-op windows at per-GPU shapes the suite runs (full ops on one GPU)
L8B_DECODE = dict(B=8, N=8192, e=4096, h=32, kv=8, d=128, f=14336)
GRID = {
    "gemm": [(dict(kind="single", case="C1", shape=dict(M=M, K=8192, N=N), world=8, mesh=[8]), "gemm")
             for M in (1024, 4096) for N in (1792, 5120)],
    "skinny": [(dict(kind="llama_decode", L=1, sizes=dict(L8B_DECODE, B=B), world=8, mesh=[8]), op)
               for B in (1, 8) for op in ("q_0", "up_0")],
    "decode": [(dict(kind="llama_decode", L=1, sizes=dict(L8B_DECODE, B=B, N=N), world=8, mesh=[8]), "attn_0")
               for B in (8, 32) for N in (8192, 32768)],
    "ew": [(dict(kind="single", case="C3", shape=dict(M=M, H=8192), world=8, mesh=[8]), op)
           for M in (128, 2048) for op in ("norm", "add")],
}


def _specs(wd, op):
    """(graph, window kernel graph, skeleton (kind, record), general (kind, record)) of the skeleton-selected plan"""
    from autokernel.mesh.ir import Tiling
    from autokernel.price import machine as PM
    from autokernel.search.boundary import Kappa, windows
    from autokernel.search.export import _codegen_record
    from autokernel.search.providers import (GenProvider, any_skeleton_executable, codegen_spec,
                                             general_codegen_spec)
    from autokernel.workloads.registry import workload
    m, _ = PM.load(os.environ["AK_MACHINE"])
    g, _ = workload(wd)
    w = next(w for w in windows(g, max_ops=1) if w.ops == (op,))
    k = Kappa(w, {op: Tiling("mesh", op, ())}, {}, {})
    e = GenProvider(m, executable=any_skeleton_executable).price(g, k)
    if e is None and w.n_dots == 2:
        # no WGMMA-feasible plan (decode attention: a few query rows per KV head), so the search never hands one to
        # the mma.sync decode skeleton: its own plan point -- (KV head, batch) grid, split-KV over 8 CTAs, 64-key loop
        import types
        from autokernel.kernel.kir import cta_tiling, derive, gpu_tiling
        from autokernel.kernel.lower_ops import lower
        kg = lower(g, [op], k.tilings)
        heads = [a for a in kg.order if a in ("g", "b")]
        plan = derive(kg, gpu_tiling(kg.key, tuple((a, 1) for a in heads) + (("k", kg.axes["k"] // 8),), (("k", 64),)),
                      cta_tiling(kg.key, pattern="coop", consumer_wgs=1))
        e = types.SimpleNamespace(plan=plan, provider="gen", rename=None, kernel=None)
    if e is None:
        return g, None, None, None, None
    skel = codegen_spec(g, k, e)
    gen = general_codegen_spec(g, k, e)
    rec = lambda ks, x=e: (ks[0], _codegen_record(x.plan.kg, w.ops, *ks)) if ks is not None else None   # noqa: E731
    # the general engine's own best plan for the window (its tiles; a skeleton may re-tile internally)
    best = GenProvider(m, only_general=True).price(g, k)
    own = rec(best.codegen, best) if best is not None and getattr(best, "codegen", None) else None
    return g, e.plan.kg, rec(skel), rec(gen), own


def _run(shim, torch, g, kg, record, seed, iters, warmup):
    """run one kernel record through Interpreter.run_kernel (verify/gates.py's binding); (rel errors, median us)"""
    from autokernel.kernel.lower_ops import out_axes
    from autokernel.kernel.refeval_torch import result
    from autokernel.runtime.interp import Interpreter
    from autokernel.verify.gates import _storage
    torch.manual_seed(seed)
    shim.buf = {}
    for n, bt in kg.inputs.items():
        shape = [kg.axes[a] for a in bt.axes]
        dt = torch.float32 if bt.dtype in ("fp32", "float32") else torch.bfloat16
        x = torch.randn(*shape, device="cuda")
        if n.startswith("g"):
            x = 1.0 + 0.05 * x
        shim.buf[n] = x.to(dt).reshape(_storage(g, kg, n, bt.axes))
    outs = list(kg.outputs) + list(kg.stats)
    for n in outs:
        dt = torch.float32 if kg.dtypes.get(n, "bf16") in ("fp32", "float32") else torch.bfloat16
        shim.buf[n] = torch.zeros(*_storage(g, kg, n, out_axes(g, kg, n)), device="cuda", dtype=dt)
    task = SimpleNamespace(id=f"P:{seed}", kind="kernel", args=dict(
        ins={n: n for n in kg.inputs}, outs={n: n for n in outs}, spec=record, modes={}, rread={}, views={}, staged=None))
    Interpreter.run_kernel(shim, task)
    torch.cuda.synchronize()
    ins = {n: shim.buf[n].reshape([kg.axes[a] for a in bt.axes]) for n, bt in kg.inputs.items()}
    rels = {}
    written = set(record.get("outputs") or []) or set(outs)      # (a plan priced without statistics writes no lse)
    for n, e in list(kg.outputs.items()) + list(kg.stats.items()):
        if n not in written:
            continue
        ref = result(e, ins, list(kg.order), list(out_axes(g, kg, n)), kg.axes, torch.float64)
        got = shim.buf[n].double().reshape(ref.shape)
        rb = float((ref.to(shim.buf[n].dtype).double() - ref).norm() / (ref.norm() + 1e-30))
        rels[n] = (float((got - ref).norm() / (ref.norm() + 1e-30)), rb)
    for _ in range(warmup):
        Interpreter.run_kernel(shim, task)
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    times = []
    for _ in range(iters):
        start.record()
        Interpreter.run_kernel(shim, task)
        end.record()
        end.synchronize()
        times.append(start.elapsed_time(end) * 1e3)
    shim.gen.clear()
    return rels, statistics.median(times)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", required=True)
    ap.add_argument("--only", default="")
    ap.add_argument("--iters", type=int, default=50)
    ap.add_argument("--warmup", type=int, default=5)
    ap.add_argument("--tol", type=float, default=1.10)
    args = ap.parse_args()
    import torch

    from autokernel.runtime.interp import Interpreter
    torch.cuda.set_device(0)
    dev = torch.device("cuda", 0)

    class _Shim:                                  # a one-GPU interpreter: its kernel launch path, no plan
        def __init__(self):
            self.gen, self.rank, self.world, self.device, self.buf, self.symm = {}, 0, 1, dev, {}, None
            self.op_frags, self.ptabs, self.adam_steps, self.peer_buf, self.mc_ptr = {}, {}, {}, {}, {}

        def _input(self, bid, view=None):
            return self.buf[bid]

        def _check_input_storage(self, *a, **k):
            return None

        def __getattr__(self, name):              # every other Interpreter method, bound to this shim
            attr = getattr(Interpreter, name)
            return attr.__get__(self) if callable(attr) else attr
    shim = _Shim()
    bad = 0
    with open(args.out, "a") as f:
        for skeleton, cases in GRID.items():
            if args.only and skeleton not in args.only.split(","):
                continue
            for i, (wd, op) in enumerate(cases):
                row = dict(kind=skeleton, workload=wd, op=op, t=time.time())
                try:
                    g, kg, skel, gen, own = _specs(wd, op)
                    if skel is None or skel[0] != skeleton:
                        row.update(status="NO_SKELETON_PLAN", got=skel and skel[0])
                    else:
                        res = {}
                        for name, ks in (("skeleton", skel), ("general", gen), ("general_best", own)):
                            if ks is None:
                                continue
                            rels, us = _run(shim, torch, g, kg, ks[1], i, args.iters, args.warmup)
                            ok = all(r <= 2 * rb + 1e-3 for r, rb in rels.values())
                            res[name] = dict(us=us, rels=rels, g1=ok)
                        best = min((res[n]["us"] for n in ("general", "general_best") if n in res), default=None)
                        if best is None:
                            row.update(status="NO_GENERAL_SPEC", **res)
                        else:
                            ratio = best / res["skeleton"]["us"]
                            status = ("OK" if ratio <= args.tol else "SLOWER") if all(v["g1"] for v in res.values()) else "G1_FAIL"
                            row.update(status=status, ratio=ratio, **res)
                except Exception as ex:  # noqa: BLE001
                    row.update(status=f"ERROR {type(ex).__name__}: {str(ex)[:200]}")
                bad += row["status"] != "OK"
                f.write(json.dumps(row, default=str) + "\n")
                f.flush()
                print(f"PARITY {skeleton:7s} {op:8s} {json.dumps(wd.get('shape') or wd.get('sizes'))[:70]:70s} {row['status']:16s} "
                      + " ".join(f"{n} {row[n]['us']:9.2f} us" for n in ("skeleton", "general", "general_best") if isinstance(row.get(n), dict))
                      + (f"  x{row['ratio']:.2f}" if "ratio" in row else ""), flush=True)
    print("PARITY", "PASS" if not bad else f"{bad} not at parity", flush=True)
    sys.exit(0)


if __name__ == "__main__":
    main()
