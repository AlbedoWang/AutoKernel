"""MirageProvider (the ablation "providers = lib + mirage"): Mirage's µGraph kernels as leaves of the
mesh-level solver.  A window is offered to Mirage when it is exactly one of the µGraphs Mirage's search finds for these
ops (baselines/mirage_build.py builders) and all its boundaries are local:

  norm_linear   rmsnorm(X) * G then one linear   (the norm's outputs used by nothing else)   Y = (rms(X) G) W
  gated_mlp     up, gate (same input), silu_mul   (G / H used by nothing else)                Ha = silu(X Wg) (X Wu)

Its price is Mirage's own tuned time on this machine (Mirage's search knobs re-selected per shape by profiling, as
superoptimize() does), read from plans/<machine>/mirage.jsonl rows
{tag, kind, geo, cand, ms, err}; matches without a row are collected (`missing`) for the tuning run.  Mirage's
numerics (no rms eps, bf16 accumulation in shared memory) put it outside G1's strict tolerance: its kernels are
gated with the relaxed tolerance of that ablation and tagged provider=mirage."""
from __future__ import annotations

import json
import os

from autokernel.mesh.classify import classify


def _local(g, k, t):
    """local shape of tensor t under the window's boundary layouts"""
    from autokernel.mesh.ir import layout_of
    lay = k.ins.get(t) or k.outs.get(t)
    if lay is None:
        for n in k.window.ops:
            op = g.op_by_name(n)
            if t in op.inputs + op.outputs:
                lay = layout_of(g, t, k.tilings[n], "in" if t in op.inputs else "out")
                break
    shape = []
    for a in g.tensors[t].axes:
        parts = g.axes[a].parts or (a,)
        for p in parts:
            n = g.axes[p].size
            for u, st in lay.per_unit:
                if st.kind == "S" and st.axis == p:
                    n //= g.mesh.size(u)
            shape.append(n)
    return shape


def _matmul_geometry(g, k, op, binding):
    """Match Mirage's row-major [M, K] @ [K, N] -> [M, N] kernel ports."""
    if not binding.roles.get("natural") or len(binding.roles["contract"]) != 1:
        return None
    x, w = binding.inputs
    out, = op.outputs
    renames = binding.spec.get("rename", {})
    axes = []
    for name in (x, w, out):
        tensor = g.tensors[name]
        if tensor.dtype != "bf16" or len(tensor.axes) != 2 or any(g.axes[a].parts for a in tensor.axes):
            return None
        rename = renames.get(name, {})
        axes.append(tuple(rename.get(a, a) for a in tensor.axes))
    (m, ka), (kw, n), dst = axes
    if ka != kw or dst != (m, n):
        return None
    M, K = _local(g, k, x)
    WK, N = _local(g, k, w)
    if WK != K or _local(g, k, out) != [M, N]:
        return None
    return M, K, N


def match(g, k):
    """(kind, geo, binds) when window k is one of Mirage's µGraphs with local boundaries, else None.  binds: Mirage's
    input order as tensor names, the output name, and the weight layout ([K, N] row-major expected)"""
    if k.modes or getattr(k, "hooks", None):
        return None
    ops = [g.op_by_name(n) for n in k.window.ops]
    if len(ops) not in (2, 3):
        return None
    bindings = [classify(g, op) for op in ops]
    if any(b is None for b in bindings):
        return None
    kinds = [b.kind for b in bindings]
    exported = set(k.outs)
    if kinds == ["rowwise", "einsum"] and bindings[0].spec.get("fn") == "rmsnorm":
        norm, lin = ops
        rms, mm = bindings
        if len(rms.inputs) != 2 or mm.inputs[0] != norm.outputs[0] or set(lin.outputs) != exported:
            return None
        dims = _matmul_geometry(g, k, lin, mm)
        if dims is None:
            return None
        M, K, N = dims
        x, gain = rms.inputs
        if (_local(g, k, x) != [M, K] or _local(g, k, gain) != [K]
                or any(g.tensors[t].dtype != "bf16" for t in (x, gain))
                or rms.spec["reduce_axis"] != g.tensors[x].axes[-1]):
            return None
        w = mm.inputs[1]
        return "norm_linear", dict(M=M, K=K, N=N), dict(ins=[x, gain, w], out=lin.outputs[0])
    if kinds == ["einsum", "einsum", "elementwise"] and bindings[-1].spec.get("fn") == "silu_mul":
        e1, e2, act = ops
        mm1, mm2, activation = bindings
        if len(activation.inputs) != 2:
            return None
        gt, ht = activation.inputs
        by_out = {e1.outputs[0]: mm1, e2.outputs[0]: mm2}
        if set(by_out) != {gt, ht} or mm1.inputs[0] != mm2.inputs[0] or set(act.outputs) != exported:
            return None
        dims = _matmul_geometry(g, k, e1, mm1)
        if dims is None or dims != _matmul_geometry(g, k, e2, mm2):
            return None
        M, K, N = dims
        out, = act.outputs
        if (g.tensors[out].dtype != "bf16" or g.tensors[gt].axes != g.tensors[out].axes
                or g.tensors[ht].axes != g.tensors[out].axes or _local(g, k, out) != [M, N]):
            return None
        x = mm1.inputs[0]
        wg, wu = by_out[gt].inputs[1], by_out[ht].inputs[1]
        # Mirage's gated MLP: out = silu(X W1) * (X W2)
        return "gated_mlp", dict(M=M, K=K, N=N), dict(ins=[x, wg, wu], out=out)
    return None


def tag(kind, geo):
    return f"{kind}|g2|{json.dumps(geo, sort_keys=True)}"       # the tuning cache key (mirage.jsonl "tag")


class MirageProvider:
    name = "mirage"

    def __init__(self, table_path):
        self.path = table_path
        self.rows = {}
        if table_path and os.path.exists(table_path):
            for ln in open(table_path):
                if ln.startswith("{"):
                    r = json.loads(ln)
                    self.rows[r["tag"]] = r
        self.missing = {}
        self.calls = 0

    def price(self, g, k):
        """a provider entry for window k (or None)"""
        from types import SimpleNamespace
        self.calls += 1
        mt = match(g, k)
        if mt is None:
            return None
        kind, geo, binds = mt
        tg = tag(kind, geo)
        row = self.rows.get(tg)
        if row is None:
            self.missing[tg] = dict(kind=kind, geo=geo)
            return None
        if not row.get("cand") or not row.get("ms") or (row.get("err") or 0) > 0.05:
            return None                                         # no correct Mirage kernel at this shape
        t = row["ms"] * 1e-3
        if os.environ.get("AK_MIRAGE_FORCE"):         # functional tests of the execution path only: always chosen
            t = 1e-9
        spec = dict(kind="mirage", mkind=kind, geo=geo, cand=row["cand"], ins=binds["ins"], out=binds["out"])
        return SimpleNamespace(price=t, link_load=0.0, plan=None, codegen=("mirage", spec), measure_key="mirage|" + tg,
                               measured=True, alts=[], analytic=t, family_key=("mirage", kind), variant="mirage", provider="mirage")

    def write_missing(self, path):
        with open(path, "a") as f:
            for tg, d in self.missing.items():
                f.write(json.dumps(dict(tag=tg, **d)) + "\n")


def bl_mirage():
    """the Mirage build / launch helpers (baselines/mirage_build.py)"""
    from autokernel.baselines import mirage_build
    return mirage_build


def mspec(sp, cc=90):
    """bl_mirage's spec of the tuned kernel"""
    return dict(kind=sp["mkind"], cc=cc, dtype="bf16", **sp["geo"], **sp["cand"])


def operands(sp, tensors):
    """Mirage's input list from {name: tensor} (gain as [1, K]); every operand contiguous"""
    xs = [tensors[n].contiguous() for n in sp["ins"]]
    if sp["mkind"] == "norm_linear":
        xs[1] = xs[1].reshape(1, -1)
    return xs
