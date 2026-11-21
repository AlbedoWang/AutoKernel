"""Mirage's µGraphs imported (kernel/mugraph.py) -- every checkpoint in
mirage/benchmark/saved_mugraphs plus the reference µGraphs of mirage/demo/reference_mugraphs (QK-norm attention:
chameleon.py) -- each µGraph checked against its benchmark's computation in fp64 (equivalent µGraphs only go on), then
every distinct graph-defined kernel derived as our plan (its grid / for-loop as the gpu tiling; the same structure with
smaller tiles when the general engine's shared memory does not hold Mirage's tile), emitted by the general generator,
compiled (in parallel) and run on one GPU against the fp64 reference of the kernel on the same bf16 inputs (gate G1).
usage: python -m tests.gpu.test_mugraph [--mirage ~/baselines/mirage] [--limit N] [--jobs 16]"""
import argparse
import collections
import glob
import os
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np  # noqa: E402
import torch  # noqa: E402

from autokernel.codegen.general import GEN, EngineError, WarpKernel, engine_source  # noqa: E402
from autokernel.kernel.expr import struct_key  # noqa: E402
from autokernel.kernel.kir import Illegal, derive  # noqa: E402
from autokernel.kernel.lower_plan import lower_plan  # noqa: E402
from autokernel.kernel.mugraph import evaluate_einsum, import_mugraph, load, record_python, run_numpy  # noqa: E402
from autokernel.kernel.refeval import rel_err  # noqa: E402
from autokernel.search.providers import retiled  # noqa: E402


def rmsn(x):
    return x / np.sqrt((x * x).mean(-1, keepdims=True))


def silu(x):
    return x / (1 + np.exp(-x))


def attn(q, k, v):
    e = np.exp(q @ k)
    return (e / e.sum(-1, keepdims=True)) @ v


TARGET = {"gated_mlp": lambda X, W1, W2: silu(X @ W1) * (X @ W2), "gqa": attn, "mha": attn, "mqa": attn,
          "lora": lambda X, W, A, B: X @ W + (X @ A) @ B, "ntrans": lambda H, X, al: rmsn(X + al * (rmsn(H) + X)),
          "qknorm_gqa": lambda Q, K, V: attn(rmsn(Q), K, rmsn(V)), "rmsnorm": lambda X, W: rmsn(X) @ W,
          "chameleon": lambda Q, K, V: attn(rmsn(Q), K, rmsn(V)), "group_query_attention": attn,
          "group_query_attention_online": attn, "rms_norm": lambda X, W: rmsn(X) @ W}
ATTN = {"gqa", "mha", "mqa", "qknorm_gqa", "chameleon", "group_query_attention", "group_query_attention_online"}


def sources(root):
    out = []
    for f in sorted(glob.glob(os.path.join(root, "benchmark", "saved_mugraphs", "*.json"))):
        base = os.path.basename(f)[:-5]
        out.append((base, base.replace("single_", "").replace("_bs1", "").replace("_bs8", ""), load(f)))
    for n in ("chameleon", "group_query_attention", "group_query_attention_online", "gated_mlp", "rms_norm"):
        p = os.path.join(root, "demo", "reference_mugraphs", f"{n}.py")
        if os.path.exists(p):
            out.append(("ref_" + n, n, [record_python(p)]))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mirage", default=os.path.expanduser("~/baselines/mirage"))
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--jobs", type=int, default=16)
    ap.add_argument("--tol", type=float, default=2e-2)
    args = ap.parse_args()
    uniq, per_src = {}, []
    for base, key, mus in sources(args.mirage):
        c = collections.Counter()
        for i, mu in enumerate(mus):
            imp = import_mugraph(mu, f"{base}_{i}")
            c["imported"] += 1
            rng = np.random.default_rng(i)
            ins = {g: rng.standard_normal(d) * (0.3 if key in ATTN else 1.0) for g, d in imp.inputs}
            try:
                out = run_numpy(imp, ins)[imp.outputs[0]]
                ref = TARGET[key](*[ins[g] for g, _ in imp.inputs])
                eq = bool(np.isfinite(out).all()) and float(np.abs(out - ref).max() / np.abs(ref).max()) < 1e-9
            except Exception:  # noqa: BLE001
                eq = False
            c["equivalent" if eq else "not_equivalent"] += 1
            if not eq:
                continue
            for k in imp.kernels:
                if k.kind != "custom":
                    continue
                sk = (repr(sorted((n, str(struct_key(e))) for n, e in k.kg.outputs.items())), tuple(sorted(k.kg.axes.items())),
                      tuple((n, b.axes) for n, b in sorted(k.kg.inputs.items())), k.grid, k.serial)
                if sk not in uniq:
                    uniq[sk] = (base, i, k, imp, key)
        per_src.append((base, dict(c)))
    for base, c in per_src:
        print(f"{base:30s} {c}", flush=True)
    items = list(uniq.values())
    if args.limit:
        items = items[: args.limit]
    # ---- plans and sources (Mirage's tiling, else the same structure with smaller tiles)
    built, fails = [], collections.Counter()
    for base, i, k, imp, key in items:
        gpu, cta = k.tiling()
        try:
            plan = derive(k.kg, gpu, cta, relaxed=True)
        except Illegal as e:
            fails["derive: " + str(e)[:60]] += 1
            continue
        storage = {n: tuple(a for ps in imp.layout[g] for a, sz in ps if sz > 1) for g, n in k.outs.items()}
        got = None
        for q in retiled(plan):
            try:
                P = lower_plan(q)
                src, em = engine_source(P, "ak_g", storage)
                got = (q, P, q is not plan)
                break
            except (EngineError, Illegal):
                continue
        if got is None:
            fails["no tile program fits"] += 1
            continue
        built.append((base, i, k, imp, key, storage) + got)
    print(f"distinct kernels {len(items)}  emitted {len(built)}  (retiled {sum(1 for b in built if b[-1])})  failed {dict(fails)}",
          flush=True)
    # ---- compile in parallel
    def mk(b):
        try:
            return WarpKernel(b[7], storage=b[5])
        except Exception as e:  # noqa: BLE001
            return e
    os.makedirs(GEN, exist_ok=True)
    with ThreadPoolExecutor(args.jobs) as ex:
        kernels = list(ex.map(mk, built))
    # ---- G1
    bad, worst_all = 0, 0.0
    for b, kk in zip(built, kernels):
        base, i, k, imp, key, storage, q, P, ret = b
        if isinstance(kk, Exception):
            bad += 1
            print(f"{k.name:28s} BUILD FAIL {type(kk).__name__}: {str(kk)[:200]}", flush=True)
            continue
        g = torch.Generator().manual_seed(0)
        ins, env = {}, {}
        for n, bt in k.kg.inputs.items():
            x = (torch.randn([k.kg.axes[a] for a in bt.axes], generator=g) * (0.3 if key in ATTN else 1.0)).to(torch.bfloat16)
            ins[n] = x.cuda()
            env[n] = x.double().numpy()
        outs, refs = {}, {}
        for n in kk.outputs:
            arr, axes = evaluate_einsum(k.kg.outputs[n], env, k.kg.axes)
            want = storage[n]
            refs[n] = np.transpose(arr, [axes.index(a) for a in want]) if axes else arr
            outs[n] = torch.full(refs[n].shape, float("nan"), dtype=torch.bfloat16, device="cuda")
        worst = 0.0
        for _ in range(2):                                  # twice: split arrival counters reset themselves
            kk(ins, outs)
            torch.cuda.synchronize()
            for n in kk.outputs:
                worst = max(worst, rel_err(outs[n].double().cpu().numpy(), refs[n]))
        ok = worst <= args.tol
        bad += not ok
        worst_all = max(worst_all, worst)
        print(f"{k.name:28s} grid {list(q.gpu.map and [(t.axis, t.tile) for t in q.gpu.map])} serial {list(q.gpu.serial)}"
              f"{' (retiled)' if ret else ''}  smem {kk.em.smem:6d}  rel {worst:.2e}  {'OK' if ok else 'FAIL'}", flush=True)
    print(f"G1: {len(built) - bad} of {len(built)} OK, worst rel {worst_all:.2e}", flush=True)
    print("ALL OK" if bad == 0 and not fails else f"{bad} FAILED, {sum(fails.values())} not emitted", flush=True)
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
