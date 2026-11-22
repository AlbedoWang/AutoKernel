"""Measurement harness: CUDA-graph replay timing of a plan, correctness against the fp32
single-GPU reference, memory accounting (arena vs predicted), JSONL records."""
from __future__ import annotations

import json
import math
import os
import statistics
import time

import torch
import torch.distributed as dist

from autokernel.runtime import lib as lib
from autokernel.runtime.expression import DefinedValues
from autokernel.runtime.interp import Interpreter


def _init_value(g, t, gen, device="cpu"):
    """the seeded value of one parameter / input (gen: the torch.Generator on `device` to draw from)"""
    shp = tuple(g.axes[a].size for a in g.tensors[t].axes)
    meta = getattr(g, "meta", None) or {}
    kw = dict(generator=gen, device=device)
    if g.tensors[t].dtype.startswith("int"):
        init = (meta.get("int_init") or {}).get(t)
        # graph-declared integer inputs: "arange" (ids along the axis) or an exclusive upper bound (random ids);
        # else the routing index: the traced expert ids recorded on the graph (random valid ids otherwise)
        if init == "arange":
            return torch.arange(shp[0], dtype=torch.int32, device=device)
        if isinstance(init, int):
            return torch.randint(0, init, shp, **kw).to(torch.int32)
        if isinstance(meta.get("idx"), dict) and t in meta["idx"]:       # one routing per layer (workloads/models.py)
            return torch.as_tensor(meta["idx"][t]).reshape(shp).to(torch.int32).to(device)
        if meta.get("idx") is not None and not isinstance(meta.get("idx"), dict):
            return torch.as_tensor(meta["idx"]).reshape(shp).to(torch.int32).to(device)
        return torch.randint(0, int(meta.get("experts", 1)), shp, **kw).to(torch.int32)
    if t.startswith("g"):
        return 1.0 + 0.05 * torch.randn(shp, **kw)
    if t in g.params:
        fan_in = shp[0] if len(shp) > 1 else 1
        if t.startswith("We"):
            fan_in = shp[1]                                 # [experts, in, out]
        return torch.randn(shp, **kw) / (fan_in ** 0.5)
    if t == "wts" or t.startswith("wts_"):
        return torch.softmax(torch.randn(shp, **kw), dim=-1)
    return torch.randn(shp, **kw)


def seeded_values(g, seed=0, device="cpu"):
    """Global primary parameters and inputs, identical on every rank."""
    gen = torch.Generator().manual_seed(seed)
    return {t: _init_value(g, t, gen) for t in (*g.inputs, *g.params) if t not in g.definitions}


class LazyValues:
    """seeded_values for plans whose global tensors do not fit every rank's host (70B, MoE): each tensor drawn when the
    interpreter asks for it, on `device`, from its own seed (crc32 of the name), and not kept -- identical on every rank,
    but not the values seeded_values draws"""

    def __init__(self, g, seed=0, device="cuda"):
        self.g, self.seed, self.device = g, seed, device

    def __getitem__(self, t):
        if t in self.g.definitions:
            return DefinedValues(self.g, self, self.device)[t]
        import zlib
        gen = torch.Generator(device=self.device).manual_seed(self.seed * 1000003 + zlib.crc32(t.encode()))
        return _init_value(self.g, t, gen, self.device)

    def __contains__(self, t):
        return t in self.g.inputs or t in self.g.params

    def keys(self):
        return list(self.g.inputs) + list(self.g.params)


def agree(x, op=dist.ReduceOp.MAX):
    t = torch.tensor([float(x)], device="cuda")
    dist.all_reduce(t, op=op)
    return t.item()


def _ref_bytes(g, esize):
    """bytes of every global tensor of g at esize bytes per element (composite axes multiply out)"""
    def size(a):
        ax = g.axes[a]
        return math.prod(size(p) for p in ax.parts) if ax.parts else ax.size
    return sum(esize * math.prod(size(a) for a in g.tensors[t].axes) for t in g.tensors)


def check(interp: Interpreter, ref, tol=3e-2, verbose=False):
    """relative error of every checked buffer vs the fp32 reference.  Every rank calls this (the parts are
    streamed rank by rank, interp.rel_error); ref is rank 0's reference dict (None elsewhere), rank 0 compares."""
    worst = 0.0
    rows = []
    for c in interp.plan.checks:
        rel = interp.rel_error(c["buffer"], c["tensor"], ref[c["tensor"]] if ref is not None else None)
        worst = max(worst, rel)
        rows.append((c["tensor"], rel))
        if verbose and interp.rank == 0:
            print(f"   check {c['tensor']:14s} rel {rel:.2e}", flush=True)
    return worst, rows


def time_graph(interp: Interpreter, n_replays=None, trials=5, warm=3):
    pred = interp.plan.pred_us or 1e4
    n = n_replays or max(5, int(100e3 / pred))
    for _ in range(warm):
        interp.replay()
    torch.cuda.synchronize()
    res = []
    for _ in range(trials):
        dist.barrier()
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record()
        for _ in range(n):
            interp.replay()
        b.record()
        b.synchronize()
        res.append(agree(a.elapsed_time(b) / n))
    res.sort()
    return dict(ms=statistics.median(res), p10=res[0], p90=res[-1], n_replays=n, trials=trials)


def run(g, asg, plan, rank, world, seed=0, verbose=True, do_graph=True, tol=3e-2, tag="", out=None, ref_dtype=torch.float32,
        post=None, ref_auto=False):
    """build, check once eagerly, capture, time, and record.  Returns the record dict.  post(interp, ref, ok(rel)) -> dict:
    an extra gate run after the timed replays (verify/soak.py: G3), merged into the record.  ref_dtype=None: no
    single-GPU reference (plans too large for one; tools/check_ops.py checks them op by op) -- lazily drawn values, timed
    only, status UNCHECKED."""
    vals = LazyValues(g, seed, device="cuda") if ref_dtype is None else seeded_values(g, seed)
    t0 = time.time()
    interp = Interpreter(g, plan, rank, world, vals, asg)
    build_s = time.time() - t0
    torch.cuda.synchronize()
    dist.barrier()                      # both ranks fully built (symmetric buffers initialised) before anyone reads a peer
    # a training step updates its parameters / optimizer states in place: keep them to rerun the same step
    snap = {b: x.to("cpu") for b, x in interp.buf.items() if b.startswith(("P:", "S:", "I:"))}     # host copy
    steps0 = {k: v.clone() for k, v in getattr(interp, "adam_steps", {}).items()}
    torch.cuda.reset_peak_memory_stats()
    interp.step()
    torch.cuda.synchronize()
    eager_peak = torch.cuda.max_memory_allocated()
    err_eager = interp.symm.check_err() if interp.symm is not None else False
    if err_eager:
        # a bounded spin timed out: on the first step this is almost always one rank still JIT-compiling a
        # kernel while the other waits at a barrier / flag -- every kernel is compiled now, so run it again, from the
        # same parameters and states (the timed-out step may have applied an update computed from stale data)
        dist.barrier()
        for b, x in snap.items():
            interp.buf[b].copy_(x)
        for k, v in steps0.items():
            interp.adam_steps[k].copy_(v)
        torch.cuda.synchronize()
        dist.barrier()
        interp.step()
        torch.cuda.synchronize()
        err_eager = interp.symm.check_err()
    del snap
    if ref_dtype is not None and ref_dtype == torch.float32 and not os.environ.get("AK_REF_FP32") and \
            _ref_bytes(g, 4) > 0.35 * torch.cuda.get_device_properties(torch.cuda.current_device()).total_memory:
        ref_dtype = torch.bfloat16      # the fp32 single-GPU reference would not fit next to the plan's own buffers
    drift = 0.0
    if ref_auto and ref_dtype == torch.bfloat16:
        # the caller's bf16 choice was a static size rule: an fp32 reference (and so the drift gate) is taken whenever
        # it fits next to the plan's own buffers on rank 0 now
        torch.cuda.empty_cache()
        fits = rank != 0 or _ref_bytes(g, 4) * 1.15 < torch.cuda.mem_get_info()[0]
        if agree(1.0 if fits else 0.0, op=dist.ReduceOp.MIN) > 0:
            ref_dtype = torch.float32
    if ref_dtype is None:
        ref, worst, rows = None, 0.0, []
    else:
        # bf16 drift: how far the single-GPU bf16 reference itself is from the fp32 one on the checked tensors.  Deep
        # stacks of bf16 layers drift by rounding alone (32 Llama-8B decode layers: 5.3% at the logits), so a fixed
        # tolerance fails a correct plan; the gate is max(tol, 2 x drift) -- a plan computing in bf16 must be about as
        # far from fp32 as the bf16 reference is, not farther
        keep = {}
        if ref_dtype == torch.float32 and rank == 0 and os.environ.get("AK_REF_DRIFT", "1") != "0":
            rb = lib.reference(g, vals, dtype=torch.bfloat16)
            keep = {c["tensor"]: rb[c["tensor"]] for c in interp.plan.checks}
            del rb
            torch.cuda.empty_cache()
        ref = lib.reference(g, vals, dtype=ref_dtype) if rank == 0 else None
        for t, xb in keep.items():
            r = ref[t].float().reshape(xb.shape)
            drift = max(drift, float((xb.float() - r).norm() / (r.norm() + 1e-12)))
        del keep
        drift = agree(drift)
        # every rank participates in the gathers; rank 0 compares
        worst, rows = check(interp, ref, tol, verbose)
        worst = agree(worst)
    tol = max(tol, 2.0 * drift)
    rec = dict(tag=tag, plan_id=plan.plan_id, graph_key=plan.graph_key, world=world, pred_us=plan.pred_us,
               real_kinds=sorted({r.kind + (f":{r.chunks}" if r.chunks else "") for r in asg.real.values()}) if asg is not None else None,
               pred_peak_GB=plan.pred_peak_bytes / 1e9, arena_GB={k: v / 1e9 for k, v in interp.arena_bytes.items()},
               peak_live_GB={k: v / 1e9 for k, v in interp.peak_live.items()}, eager_peak_GB=eager_peak / 1e9,
               check_rel=worst, checks=rows, build_s=build_s, ref=str(ref_dtype).replace("torch.", ""), bf16_drift=drift,
               tol=tol,
               status=("ERR" if err_eager else ("UNCHECKED" if ref_dtype is None else ("OK" if worst < tol else "CHECK_FAIL"))))
    if do_graph and worst < tol and not err_eager:
        try:
            interp.capture()
            tm = time_graph(interp)
            rec.update(tm)
            rec["mode"] = "graph"
            if interp.symm is not None and interp.symm.check_err():
                rec["status"] = "ERR"           # a bounded spin timed out during the timed replays
        except Exception as e:  # noqa: BLE001
            rec["status"] = f"CAPTURE_FAIL: {type(e).__name__}: {str(e)[:200]}"
            torch.cuda.synchronize()
        if post is not None and rec["status"] == "OK":                 # (G3 compares with the reference: not UNCHECKED)
            try:
                rec.update(post(interp, ref, lambda w: w < tol))
            except Exception as e:  # noqa: BLE001
                rec.update(soak_ok=False, soak_error=f"{type(e).__name__}: {str(e)[:200]}")
                torch.cuda.synchronize()
    if rank == 0:
        print(json.dumps({k: v for k, v in rec.items() if k != "checks"}), flush=True)
        if out:
            with open(out, "a") as f:
                f.write(json.dumps(rec) + "\n")
    return rec
