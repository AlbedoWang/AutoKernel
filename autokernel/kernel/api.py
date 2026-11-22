"""The kernel-level interface: one KernelRequest per (cluster of mesh-graph ops, mesh tilings,
boundary modes, hooks, chunk count) -> KernelPlanSet = the retained kernel plans of every verified rewrite
variant, each priced (analytic kernel time + hook cost), plus the unfused library execution when no
in-kernel hook is required.  Keys are canonical JSON hashes (stable across processes).  Measurements come
back through PriceStore.record_measurement, which keeps per-family log-ratio shrinkage estimates."""
from __future__ import annotations

import copy
import hashlib
import json
import math
import os
from dataclasses import asdict, dataclass, field

from autokernel.kernel.cost import kernel_time
from autokernel.price.steps import hook_time
from autokernel.kernel.enum_kernel import enumerate_plans
from autokernel.kernel.feasible import KERNEL_HOOKS
from autokernel.kernel.kir import KernelPlan
from autokernel.kernel.lower_ops import lower
from autokernel.kernel.rewrite import RULE_BY_NAME, VariantStore, enumerate_variants


def _h(obj):
    return hashlib.sha1(json.dumps(obj, sort_keys=True, default=str).encode()).hexdigest()[:16]


@dataclass(frozen=True)
class HookSpec:
    kind: str                                  # staged_wait | ptr_select | partials | push_owner | count_progress | ...
    tensor: str                                # the boundary tensor the hook acts on
    args: tuple = ()


@dataclass(frozen=True)
class SearchBudget:
    topk: int = 8
    depth: int = 2                             # rewrite depth
    max_variants: int = 8
    allow_unstable: bool = False
    allow_lib: bool = True
    frozen_params: tuple = ()


@dataclass(frozen=True)
class KernelRequest:
    graph_key: str
    ops: tuple                                 # mesh-graph op names (one cluster, canonical order)
    tilings: tuple                             # ((op, describe of its mesh Tiling), ...)
    shapes: tuple                              # ((axis, local size), ...)
    dtypes: tuple                              # ((tensor, dtype), ...)
    modes: tuple = ()                          # ((tensor, boundary mode), ...)
    hooks: tuple = ()                          # (HookSpec, ...)
    chunks: int = 1
    world: int = 2
    profile_id: str = ""
    budget: SearchBudget = SearchBudget()

    def key(self):
        return _h(dict(graph=self.graph_key, ops=list(self.ops), tilings=list(self.tilings), shapes=list(self.shapes),
                       dtypes=list(self.dtypes),
                       modes=list(self.modes), hooks=[asdict(h) for h in self.hooks], chunks=self.chunks, world=self.world,
                       profile_id=self.profile_id, budget=asdict(self.budget)))


def request_from_ops(g, ops, tilings, hooks=(), modes=None, chunks=1, profile_id="", budget=None):
    """build the request of a cluster of mesh-graph ops under mesh tilings {op: Tiling}"""
    from autokernel.kernel.lower_ops import local_sizes
    sizes = local_sizes(g, ops, tilings)
    tensors = sorted({t for o in ops for t in g.op_by_name(o).inputs + g.op_by_name(o).outputs})
    return KernelRequest(g.key(), tuple(ops), tuple((o, tilings[o].describe()) for o in ops),
                         tuple(sorted(sizes.items())), tuple((t, g.tensors[t].dtype) for t in tensors),
                         tuple(sorted((modes or {}).items())), tuple(hooks), chunks, g.mesh.world, profile_id,
                         budget or SearchBudget())


@dataclass
class PlanEntry:
    plan: KernelPlan                           # None for the library entry
    price: float                               # seconds: kernel time incl. hooks (or library time)
    detail: dict
    link_load: float                           # seconds the link is busy inside this kernel (fused transfers)
    smem_bytes: int
    ws_bytes: int
    hooks_supported: frozenset
    cache_key: str
    family_key: str
    provider: str                              # gen | lib
    variant: str = ""                          # rewrite trace
    measured: float = None

    def describe(self):
        body = self.plan.describe() if self.plan is not None else "library leaves"
        return f"[{self.provider}] {self.price * 1e6:.1f} us  {self.variant or '-'}  {body}"


@dataclass
class KernelPlanSet:
    request_key: str
    entries: list
    counts: dict = field(default_factory=dict)

    def best(self, provider=None):
        es = [e for e in self.entries if provider is None or e.provider == provider]
        return min(es, key=lambda e: e.price) if es else None

    def lib(self):
        return self.best("lib")

    def pareto(self):
        out, best_smem = [], math.inf
        for e in sorted(self.entries, key=lambda e: e.price):
            if e.smem_bytes < best_smem:
                out.append(e)
                best_smem = e.smem_bytes
        return out


def skeleton_of(plan: KernelPlan):
    from autokernel.kernel.kir import _dots
    nd = len(_dots(plan.kg, {}))
    if nd >= 2 and any(s.contract and any(a.norm is not None for a in s.contract.accs) for s in plan.stages):
        return "attn" if plan.split == 1 else "decode_splitkv"
    if nd >= 1:
        return "gemm_split" if plan.split > 1 else "gemm"
    return "rowwise"


def measure_key(kg, req, plan, variant_desc):
    """key of the kernel *body*, stable across processes and layers: the names-free kernel-graph key without boundary
    modes, the rewrite trace, the roles and the gpu / cta tilings (no expression node ids).  Boundary hooks are priced
    on top of the measured body by the hook formulas, so one measurement serves every hook variant."""
    identity = dict(kg=kg.canon_key(body_only=True), variant=variant_desc, roles=sorted(plan.roles.items()),
                    gpu=_strip_order(plan.gpu.describe()), cta=plan.cta.describe(), split=plan.split, profile=req.profile_id)
    if plan.merge is not None and plan.merge.site != "last_arriver":
        identity["merge_site"] = plan.merge.site
    return _h(identity)


def _strip_order(desc):
    """the in-kernel wait hooks force a rotated tile order; the body is the same kernel in natural order"""
    return desc.replace("order=rotated", "order=natural")


def family_key(plan, hooks, regime, shape_elems):
    bucket = 1 << max(0, int(math.log2(max(1, shape_elems))))
    return _h(dict(skel=skeleton_of(plan), hooks=sorted({h.split(":")[0] for h in hooks}), regime=regime, bucket=bucket))


def plan_kernels(req: KernelRequest, g, m, tab=None, variant_store=None, prices=None, arch_name="sm90",
                 tilings=None, quick=False, cache=None, stats=True, warp=False) -> KernelPlanSet:
    """search the kernel level for one request: rewrite variants x enumerated plans, priced.
    tilings: {op: mesh Tiling} (else re-derived from the request); quick: first-round enumeration; cache: dict
    keyed by the names-free kernel-graph key + boundary (isomorphic clusters of other layers hit it)."""
    tilings = tilings or {o: _tiling_of(g, req, o) for o in req.ops}
    modes = dict(req.modes)
    modes.update((h.tensor, "peer") for h in req.hooks if h.kind == "ptr_select")
    kg = lower(g, list(req.ops), tilings, boundary_modes=modes, stats=stats)
    names = kg.canon_names()
    grouped = kg.grouped
    routing = ()
    if grouped:
        names.append(grouped["idx"])
        routing = (grouped["case"], grouped["E"], grouped["ex"], grouped["tok"], grouped["tk"],
                   grouped["rows_unit"], tuple(grouped["has_tk"].get(n) for n in names))
    b = req.budget
    ckey = None
    if cache is not None:
        ports = tuple((tuple(kg.inputs[n].axes), kg.inputs[n].dtype) if n in kg.inputs
                      else ((), kg.dtypes.get(n, "bf16")) for n in names)
        ckey = (kg.canon_key(modes), ports, routing,
                tuple(sorted((h.kind, tuple(h.args)) for h in req.hooks)), req.chunks, req.world, quick, req.profile_id,
                b.topk, b.depth, b.max_variants, b.allow_unstable, b.allow_lib) + (("warp",) if warp else ())
        hit = cache.get(ckey)
        if hit is not None:
            cache["__hits__"] = cache.get("__hits__", 0) + 1
            return _renamed_set(hit, names)
        cache["__misses__"] = cache.get("__misses__", 0) + 1
    vs = None
    if variant_store is not None:
        vs = variant_store.get(kg.roots)
    if vs is None:
        vs = enumerate_variants(kg.roots, depth=b.depth, allow_unstable=b.allow_unstable, verify=False)
        if variant_store is not None:
            variant_store.put(kg.roots, vs)
    candidates = []
    for cached in vs:
        if any(name not in RULE_BY_NAME or RULE_BY_NAME[name].scope != "kernel" for name in cached.trace):
            continue
        stable = all(RULE_BY_NAME[name].stable for name in cached.trace)
        if not stable and not b.allow_unstable:
            continue
        variant = copy.copy(cached)
        variant.stable_rules = stable
        variant.fp64_ok = variant.fp32_stress_ok = variant.worst64 = None
        candidates.append(variant)
    vs = sorted(candidates, key=lambda v: (len(v.trace), v.trace))[: b.max_variants]
    hook_kinds = tuple(sorted({h.kind for h in req.hooks}))
    W = req.world
    byte_args = _hook_bytes(kg, req)
    # partials of a graph input are complete before the step starts: no cross-GPU barrier inside the kernel
    rr = [h for h in req.hooks if h.kind in ("partials", "ptr_select")]
    byte_args["barrier"] = not (rr and all("input" in h.args for h in rr))
    entries, counts = [], dict(variants=len(vs))
    for v in vs:
        kv = kg.with_roots(v.roots)
        res = enumerate_plans(kv, m, hooks=hook_kinds, arch_name=arch_name, frozen=b.frozen_params, topk=b.topk, quick=quick,
                              warp=warp)
        for k, n in res.counts.items():
            if ":" not in k:
                counts[k] = counts.get(k, 0) + n
        for c in res.kept:
            mk = measure_key(kv, req, c.plan, v.describe())
            t, link = hook_time(hook_kinds, c.price, m, W=W, chunks=req.chunks, **byte_args)
            ck = _h(dict(profile=req.profile_id, variant=v.key, shapes=list(req.shapes), dtypes=list(req.dtypes),
                         modes=list(req.modes), hooks=list(hook_kinds), chunks=req.chunks, plan=c.plan.describe()))
            pe = PlanEntry(c.plan, t, c.detail, link, c.smem, c.plan.ws_bytes, frozenset(hook_kinds), ck,
                           family_key(c.plan, hook_kinds, c.detail["regime"], _elems(kg)), "gen", v.describe())
            pe.measure_key = mk
            pe.analytic = c.price
            pe.hook_ctx = (hook_kinds, W, req.chunks, dict(byte_args))     # re-price a measured body with the hooks
            entries.append(pe)
    # unfused library execution (one library kernel per op) when no in-kernel hook is required
    if b.allow_lib and not (set(hook_kinds) & KERNEL_HOOKS) and tab is not None:
        from autokernel.price.leaf import op_time
        from autokernel.mesh.ir import Unsupported
        try:
            t_lib = sum(op_time(g, g.op_by_name(o), tilings[o], m, tab) for o in req.ops)
        except Unsupported:
            t_lib = None
        if t_lib is not None:
            ck = _h(dict(profile=req.profile_id, lib=list(req.ops), shapes=list(req.shapes), dtypes=list(req.dtypes)))
            entries.append(PlanEntry(None, t_lib, dict(regime="lib"), 0.0, 0, 0, frozenset(), ck, _h(dict(skel="lib")), "lib"))
    entries.sort(key=lambda e: e.price)
    counts["entries"] = len(entries)
    out = KernelPlanSet(req.key(), entries, counts)
    out.names = names
    if cache is not None:
        cache[ckey] = out
    return out


def _renamed_set(hit, names):
    """a cached plan set reached from an isomorphic window with other tensor names: entries are shallow copies that
    carry `rename` (cached name -> this window's name); search/export.py applies it to the plan and its codegen spec"""
    ren = {a: b for a, b in zip(getattr(hit, "names", names), names) if a != b}
    if not ren:
        return hit
    es = []
    for e in hit.entries:
        e2 = copy.copy(e)                  # cached entries are the originals (never renamed)
        e2.rename = ren
        es.append(e2)
    out = KernelPlanSet(hit.request_key, es, hit.counts)
    out.names = names
    return out


def _tiling_of(g, req, op):
    """the request carries tiling descriptions; the mesh tilings are re-derived from the graph's candidates"""
    from autokernel.mesh import candidates as C
    want = dict(req.tilings)[op]
    for t in C.tilings(g, g.op_by_name(op)):
        if t.describe() == want:
            return t
    from autokernel.mesh.ir import Tiling
    if want == "repl":
        return Tiling("mesh", op, ())
    raise KeyError(f"{op}: tiling {want} not among the op's candidates")


def _small(kg):
    """verification sizes: every axis shrunk to <= 16 (multiples kept for divisibility)"""
    out = {}
    for a, n in kg.axes.items():
        s = 8
        while s * 2 <= min(n, 16):
            s *= 2
        out[a] = min(n, s) if n >= 1 else 1
    return out


def _elems(kg):
    n = 0
    for e in kg.roots.values():
        from autokernel.kernel.expr import axes_of
        k = 1
        for a in axes_of(e):
            k *= kg.axes[a]
        n = max(n, k)
    return n


def _hook_bytes(kg, req):
    """byte arguments of the hook formulas: the gathered (full local) size of a streamed input, the size of a
    partial input read from the peers, the full (pre-scatter) output size of a pushed output"""
    from autokernel.kernel.expr import axes_of
    from autokernel.kernel.kir import DTYPE_BYTES

    def tbytes(name):
        if name in kg.inputs:
            bt = kg.inputs[name]
            n = 1
            for a in bt.axes:
                n *= kg.axes[a]
            return n * DTYPE_BYTES.get(bt.dtype, 2)
        e = kg.roots.get(name)
        if e is None:
            return 0
        n = 1
        for a in axes_of(e):
            n *= kg.axes[a]
        return n * DTYPE_BYTES.get(kg.dtypes.get(name, "bf16"), 2)
    out = dict(gathered_bytes=0, partial_bytes=0, out_full_bytes=0, mc_bytes=0, mcst_bytes=0, peer_bytes=0)
    for h in req.hooks:
        if h.kind == "staged_wait":
            out["gathered_bytes"] += tbytes(h.tensor)
        elif h.kind == "ptr_select":
            out["peer_bytes"] += tbytes(h.tensor) // max(1, req.world)
        elif h.kind in ("partials", "lamport"):
            out["partial_bytes"] += tbytes(h.tensor)
        elif h.kind in ("push_owner", "count_progress"):
            out["out_full_bytes"] += tbytes(h.tensor)
        elif h.kind == "peer_fold":
            stat = dict(req.modes).get(h.tensor, "").partition(":")[2]
            out["partial_bytes"] += (tbytes(h.tensor) + tbytes(stat)) // max(1, req.world)
        elif h.kind == "mc_reduce":
            out["mc_bytes"] += tbytes(h.tensor)          # the region the kernel reduce-loads (its local input)
        elif h.kind == "mc_store":
            out["mcst_bytes"] += tbytes(h.tensor)        # the row block the kernel stores into every rank's copy
    return out


# ----------------------------------------------------------------------------------------------- measurements
class PriceStore:
    """measured kernel times keyed by cache_key, and per-family multiplicative corrections (log-ratio means
    shrunk toward 1 with n0 pseudo-observations)"""

    N0 = 2.0

    def __init__(self, path=None):
        self.path = path
        self.rows = []
        if path and os.path.exists(path):
            for ln in open(path):
                if ln.startswith("{"):
                    self.rows.append(json.loads(ln))

    def record_measurement(self, cache_key, family, predicted, seconds, status="OK", detail=None):
        from autokernel.kernel.cost import MODEL_REV
        from autokernel.search.providers import GEN_REV
        detail = detail or {}
        row = dict(key=cache_key, family=family, pred=predicted, meas=seconds, status=status, detail=detail,
                   model_rev=MODEL_REV, gen_rev=GEN_REV.get(detail.get("kind"), 1))     # predicted by today's model
        self.rows.append(row)
        if self.path:
            with open(self.path, "a") as f:
                f.write(json.dumps(row, sort_keys=True) + "\n")
        return row

    @staticmethod
    def current(r):
        """a row whose predicted price came from the current cost model and generator revision"""
        from autokernel.kernel.cost import MODEL_REV
        from autokernel.search.providers import GEN_REV
        return r.get("model_rev", 1) == MODEL_REV and r.get("gen_rev", 1) == GEN_REV.get((r.get("detail") or {}).get("kind"), 1)

    def note_pred(self, cache_key, predicted):
        """the current model's analytic price of a kernel identity (re-pairs old measurements with today's model)"""
        self.__dict__.setdefault("_cur", {})[cache_key] = predicted

    def _logs(self, family):
        cur = self.__dict__.get("_cur", {})
        out = []
        for r in self.rows:
            recorded = r["family"]
            if isinstance(recorded, (list, tuple)) and recorded[:1] in (["general"], ("general",)):
                recorded = "general:" + "".join(recorded[1:])
            if recorded != family or r["status"] != "OK" or r["meas"] <= 0:
                continue
            pred = cur.get(r["key"]) or (r["pred"] if self.current(r) else 0.0)
            if pred > 0:
                out.append(math.log(r["meas"] / pred))
        return out

    def ratio(self, family):
        logs = self._logs(family)
        if not logs:
            return 1.0, 0
        return math.exp(sum(logs) / (len(logs) + self.N0)), len(logs)

    def _index(self):
        if getattr(self, "_ix", None) is None or self._ix[0] != len(self.rows):
            ok, bad = {}, set()
            for r in self.rows:
                if r["status"] == "OK" and r["meas"] > 0:
                    ok.setdefault(r["key"], []).append(r["meas"])
                else:
                    bad.add(r["key"])
            self._ix = (len(self.rows), ok, bad)
        return self._ix

    def measured(self, cache_key):
        ms = self._index()[1].get(cache_key)
        return sorted(ms)[len(ms) // 2] if ms else None

    def failed(self, cache_key):
        """measured, never successfully: the generated kernel fails its gates (priced out until fixed)"""
        _, ok, bad = self._index()
        return cache_key in bad and cache_key not in ok

    def sigma(self, family, prior=0.08):
        """spread of measured / predicted log-ratios in the family (prior while it has < 2 rows)"""
        logs = self._logs(family)
        if len(logs) < 2:
            return prior
        mu = sum(logs) / len(logs)
        return max(0.02, math.sqrt(sum((x - mu) ** 2 for x in logs) / (len(logs) - 1)))

    def adjust(self, predicted, family):
        r, _ = self.ratio(family)
        return predicted * r
