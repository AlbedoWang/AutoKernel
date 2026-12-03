"""Correctness gates of for exported plans (1 GPU):
  G1  every generated kernel record of a plan (exactly the spec tools/run.py executes, launched through
      Interpreter.run_kernel's own argument binding) against the torch evaluation of its window's original kernel
      graph, on random inputs; a kernel with communication hooks runs its local body (hook-free GEMMs; general-engine
      kernels with communication movers are checked by G5). For typed plans it uses declared storage and a fixed 1e-3
      relative Frobenius tolerance. The legacy reference and rounding allowance are preserved for older plans.
  G4  build legality of every compiled kernel: no register spills and <= 255 registers (ptxas -v at compile time).
The other gates run on 2 GPUs inside tools/run.py / runtime/harness.py: G2 (ERR word of every bounded in-kernel spin,
checked after the eager and the graph-replayed runs -> status ERR) and G5 (the whole step against the fp32 single-GPU
reference -> status CHECK_FAIL).  G0 (symbolic + fp64 rewrite checks) runs at variant enumeration (rewrite.py).
usage: CUDA_VISIBLE_DEVICES=0 python -m autokernel.verify.gates plans/<m>/w1_L1_step_exec.json [...]"""
import json
import os
import sys
from types import SimpleNamespace



def _local(sp, modes):
    """the spec a single GPU can run: hooked kernels as their local body"""
    if sp.get("kind", "gemm") in ("gemm", "dual") and int(sp.get("hooks", 0) or 0):
        return dict(sp, hooks=0)
    return sp


def _storage(g, kg, n, axes):
    """storage shape of kernel operand n: one dim per graph axis (a composite axis' leaf parts multiplied out), or the
    leaf shape for tensors that are not graph tensors (optimizer-state pseudo tensors)"""
    import math
    sizes = [kg.axes[a] for a in axes]
    if n not in g.tensors:
        return sizes
    out, i = [], 0
    for a in g.tensors[n].axes:
        k = len(g.axes[a].parts or (a,))
        out.append(math.prod(sizes[i:i + k]))
        i += k
    return out if i == len(sizes) else sizes


def _grouped_gate(pf, k, sp, i, shim, torch, resources):
    """G1 / G4 of a grouped (expert) kernel task: random ragged routing (one expert without rows) at the plan's
    sizes; the whole task (group table, scatter, kernel, store to pair rows) against the fp32 per-expert torch
    evaluation"""
    from autokernel.runtime import grouped as SG
    from autokernel.runtime import lib as L4
    status, rels, g4 = "OK", {}, ""
    gk = None
    try:
        gk = SG.GroupedKernel(sp)
        gk.set_device(0)
        sp2, bufs, ws = SG.synthetic(sp, routing="random", seed=i)
        L4.reset_step_cache()          # one step per gate: a previous kernel's freed routing can share this one's address
        SG.run(sp2, gk, bufs, ws, torch.cuda.current_stream().cuda_stream)
        torch.cuda.synchronize()
        ref = SG.reference(sp2, bufs)
        got = bufs[sp["out"]].float().reshape(ref.shape)
        rb = float((ref.to(torch.bfloat16).float() - ref).norm() / (ref.norm() + 1e-30))
        r = float((got - ref).norm() / (ref.norm() + 1e-30))
        rels[sp["out"]] = (r, rb)
        if not r <= 2 * rb + 1e-3:
            status = "G1_FAIL"
    except Exception as ex:  # noqa: BLE001
        status = f"G1_ERROR {type(ex).__name__}: {str(ex)[:120]}"
    for fn, rr in ((resources(gk.so) if gk is not None else None) or {}).items():
        if rr.get("spill_st", 0) > 0 or rr.get("spill_ld", 0) > 0 or rr.get("reg", 0) > 255:
            g4 = f"G4_FAIL {fn[:40]} reg {rr.get('reg')} spill {rr.get('spill_st')}/{rr.get('spill_ld')}"
    if g4 and status == "OK":
        status = g4
    return (os.path.basename(pf), k["anchor"], "grouped", status, rels)


def check_plan(pf, shim, torch):
    from autokernel.mesh.recompute import for_assignment
    from autokernel.workloads.registry import workload
    from autokernel.search import export
    from autokernel.runtime.expression import TORCH_DT
    from autokernel.runtime.interp import Interpreter, check_norms
    from autokernel.kernel.lower_ops import _leaf_axes, lower, out_axes
    from autokernel.kernel.refeval_torch import result
    from autokernel.codegen.build import resources
    d = json.load(open(pf))
    g, _ = workload(d["workload"], numerics_version=d.get("numerics_version", 0))
    asg = export.plan_from_json(d)
    g = for_assignment(g, asg)
    rows = []
    for i, k in enumerate(d["kernels"]):
        sp = _local(k["spec"], k.get("modes", {}))
        if sp.get("kind") == "general" and (
                any(m != "direct" for m in (sp.get("src_modes") or {}).values())
                or any(m != "direct" for m in (sp.get("dst_modes") or {}).values())):
            # its source is compiled with the communication movers (peers' partials, multicast, progress): no local
            # body to run on one GPU -- the step's G5 check (tools/run.py, tests/gpu/test_mechanisms.py) covers it
            modes = sorted({*(sp.get("src_modes") or {}).values(), *(sp.get("dst_modes") or {}).values()} - {"direct"})
            rows.append((os.path.basename(pf), k.get("anchor", k["ops"][0]), "general", f"SKIP_G5:{'+'.join(modes)}", {}))
            continue
        if sp.get("kind") == "grouped":
            rows.append(_grouped_gate(pf, k, sp, i, shim, torch, resources))
            continue
        from autokernel.mesh.schedule import effective_tiling                  # (the optimizer's tiling follows the parameter's residency)
        kg = lower(g, list(k["ops"]), {o: effective_tiling(g, asg, g.op_by_name(o)) for o in k["ops"]},
                   boundary_modes=dict(k.get("modes", {})), stats=False)
        torch.manual_seed(i)
        shim.buf = {}
        red = kg.reduce_axes()
        for n, bt in kg.inputs.items():
            shape = [kg.axes[a] for a in bt.axes]
            if bt.dtype.startswith("int"):
                # ids: a 1-D tensor along a reduced axis holds that axis' ids; other id tensors pick ids in its range
                dt = TORCH_DT[bt.dtype] if g.numerics_version else torch.int32
                if len(bt.axes) == 1 and bt.axes[0] in red:
                    shim.buf[n] = torch.arange(shape[0], device="cuda", dtype=dt)
                else:
                    hi = max([kg.axes[a] for a in red] or [16])
                    shim.buf[n] = torch.randint(0, hi, shape, device="cuda", dtype=dt)
                continue
            if n.endswith(":step"):                      # Adam's step count (after its increment)
                shim.buf[n] = torch.full((), 3.0, device="cuda")
                continue
            dt = TORCH_DT[bt.dtype] if g.numerics_version else (
                torch.float32 if bt.dtype in ("fp32", "float32") else torch.bfloat16)
            x = torch.randn(*shape, device="cuda")
            if n.endswith(":v"):                         # Adam's second moment
                x = x.abs()
            if n.startswith("rstd") or n.startswith("L"):
                x = x.abs() + 0.5
            if n.startswith("g"):
                x = 1.0 + 0.05 * x
            # stored as the interpreter stores it: a composite graph axis (Wo's hd) is one dim
            shim.buf[n] = x.to(dt).reshape(_storage(g, kg, n, bt.axes))
        outs = list(kg.outputs) + list(kg.stats)
        for n in outs:
            dtype = kg.dtypes.get(n, "bf16")
            dt = TORCH_DT[dtype] if g.numerics_version else (
                torch.float32 if dtype in ("fp32", "float32") else torch.bfloat16)
            shim.buf[n] = torch.zeros(*_storage(g, kg, n, out_axes(g, kg, n)), device="cuda", dtype=dt)
        task = SimpleNamespace(id=f"G1:{i}", kind="kernel", args=dict(
            ins={n: n for n in kg.inputs}, outs={n: n for n in outs}, spec=sp, modes={}, rread={}, views={}, staged=None))
        status, rels, g4 = "OK", {}, ""
        try:
            Interpreter.run_kernel(shim, task)
            torch.cuda.synchronize()
            ins = {n: shim.buf[n].reshape([kg.axes[a] for a in bt.axes]) for n, bt in kg.inputs.items()}
            elems = sum(t.numel() for t in shim.buf.values())
            rdt = (torch.float64 if not g.numerics_version and
                   elems * 8 * 3 < 0.3 * torch.cuda.get_device_properties(0).total_memory else torch.float32)
            for n, e in list(kg.outputs.items()) + list(kg.stats.items()):
                ref = result(e, ins, list(kg.order), list(out_axes(g, kg, n)), kg.axes, rdt)
                got = shim.buf[n].double().reshape(ref.shape)
                rb = float((ref.to(shim.buf[n].dtype).double() - ref).norm() / (ref.norm() + 1e-30))
                if g.numerics_version:
                    expected = ref.to(shim.buf[n].dtype)
                    actual = shim.buf[n].reshape(expected.shape)
                    if actual.is_floating_point():
                        num, den = check_norms(actual.float(), expected.float())
                        rel = (num / (den + 1e-24)) ** 0.5
                    else:
                        rel = 0.0 if torch.equal(actual, expected) else float("inf")
                else:
                    rel = float((got - ref).norm() / (ref.norm() + 1e-30))
                rels[n] = (rel, rb)
            if g.numerics_version:
                if not all(r <= 1e-3 for r, _ in rels.values()):
                    status = "G1_FAIL"
            elif not all(r <= 2 * rb + 1e-3 for r, rb in rels.values()):
                status = "G1_FAIL"
        except Exception as ex:  # noqa: BLE001
            status = f"G1_ERROR {type(ex).__name__}: {str(ex)[:120]}"
        # G4: every kernel function of the libraries this record compiled
        for obj in list(shim.gen.values()):
            so = obj["L"]._name if isinstance(obj, dict) else getattr(obj, "so", None)
            for fn, r in ((resources(so) if so else None) or {}).items():
                if r.get("spill_st", 0) > 0 or r.get("spill_ld", 0) > 0 or r.get("reg", 0) > 255:
                    g4 = f"G4_FAIL {fn[:40]} reg {r.get('reg')} spill {r.get('spill_st')}/{r.get('spill_ld')}"
        shim.gen.clear()
        if g4 and status == "OK":
            status = g4
        rows.append((os.path.basename(pf), k["anchor"], sp.get("kind", "gemm"), status, rels))
    return rows


def main():
    import torch

    from autokernel.runtime.interp import Interpreter
    torch.cuda.set_device(0)
    dev = torch.device("cuda", 0)

    class _Shim:                                  # what Interpreter.run_kernel needs of an interpreter
        def __init__(self):
            self.gen, self.rank, self.world, self.device, self.buf, self.symm = {}, 0, 1, dev, {}, None
            self.op_frags, self.ptabs, self.adam_steps, self.peer_buf, self.mc_ptr = {}, {}, {}, {}, {}

        def _input(self, bid, view=None):
            return self.buf[bid]

        def _check_input_storage(self, *a, **kw):
            return None

        def __getattr__(self, name):              # every other Interpreter method (run_general, _sms, ...), bound here
            attr = getattr(Interpreter, name)
            return attr.__get__(self) if callable(attr) else attr
    shim = _Shim()
    bad = 0
    for pf in sys.argv[1:]:
        for name, anchor, kind, status, rels in check_plan(pf, shim, torch):
            bad += status != "OK" and not status.startswith("SKIP_G5")
            print(f"GATE {name:<28} {anchor:<18} {kind:<7} {status:<10} "
                  + " ".join(f"{n}:{r:.1e}/{rb:.0e}" for n, (r, rb) in rels.items()), flush=True)
    print("GATES", "PASS" if not bad else f"FAIL {bad}", flush=True)
    return int(bool(bad))


if __name__ == "__main__":
    raise SystemExit(main())
