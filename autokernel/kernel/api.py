"""The kernel-level interface: one KernelRequest per (cluster of mesh-graph ops, mesh tilings,
boundary modes, hooks, chunk count) -> KernelPlanSet = the retained kernel plans of every verified rewrite
variant, each priced (analytic kernel time + hook cost), plus the unfused library execution when no
in-kernel hook is required.  Keys are canonical JSON hashes (stable across processes).  Measurements come
are never fed back: generated kernels are priced by the analytic model alone (kernel/cost.py)."""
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


def plan_kernels(req: KernelRequest, g, m, tab=None, variant_store=None, arch_name="sm90",
                 tilings=None, quick=False, cache=None, stats=True, warp=False) -> KernelPlanSet:
    """search the kernel level for one request: rewrite variants x enumerated plans, priced.
    tilings: {op: mesh Tiling} (else re-derived from the request); quick: first-round enumeration; cache: dict
    keyed by the names-free kernel-graph key + boundary (isomorphic clusters of other layers hit it)."""
    tilings = tilings or {o: _tiling_of(g, req, o) for o in req.ops}
    kg, modes, names, key = _lowered(req, g, tilings, quick, stats, warp)
    b = req.budget
    ckey = None
    if cache is not None:
        ckey = key
        hit = cache.get(ckey)
        if hit is not None:
            cache["__hits__"] = cache.get("__hits__", 0) + 1
            return _renamed_set(hit, names)
        disk = _price_cache_file((ckey, stats), m, arch_name)
        hit = _price_cache_read(disk)
        if hit is not None:
            cache[ckey] = hit
            cache["__disk_hits__"] = cache.get("__disk_hits__", 0) + 1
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
        if any(name not in RULE_BY_NAME for name in cached.trace):     # (cached traces of retired rules)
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
        _price_cache_write(disk, out)
    return out


def _lowered(req, g, tilings, quick, stats, warp):
    """the request's kernel graph, boundary modes, canonical tensor names and names-free cache key"""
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
    ports = tuple((tuple(kg.inputs[n].axes), kg.inputs[n].dtype) if n in kg.inputs
                  else ((), kg.dtypes.get(n, "bf16")) for n in names)
    key = (g.numerics_version, kg.canon_key(modes), ports, routing,
           tuple(sorted((h.kind, tuple(h.args)) for h in req.hooks)), req.chunks, req.world, quick, req.profile_id,
           b.topk, b.depth, b.max_variants, b.allow_unstable, b.allow_lib) + (("warp",) if warp else ())
    return kg, modes, names, key


def price_key(req, g, tilings=None, quick=False, warp=False, stats=False):
    """the key plan_kernels(req, ..., cache=...) looks the request's plan set up under (in-process cache)"""
    tilings = tilings or {o: _tiling_of(g, req, o) for o in req.ops}
    return _lowered(req, g, tilings, quick, stats, warp)[3]


# ---- the cross-process price cache ($AK_PRICE_CACHE: a directory; unset: none).  The in-process cache above is lost
# between pricing pool workers and between the part solves of tools/solve_model, which price the same windows again;
# this layer keeps each plan set in a file named by the in-process key, the lowering's `stats` switch (constant within
# one process, so absent from that key) and everything else plan_kernels reads: the
# machine and architecture, the price store and the measured leaf tables, the data of the package, the code that
# computes the entry (the module that prices and every module of the package it imports: _imported_sources), and the
# environment switches of the library leaves.  Any change there gives other files, so an entry read back is the one
# this process would compute.  Expression ids are unique per process (kernel/expr.Expr), so a read entry's nodes never
# meet this process's nodes under one id.
_CONTEXT = {}


def _imported_sources(module):
    """The source files of `module` and of every module of this package it imports, directly or through another: the
    code a call into `module` can run.  Imports are read from the sources (inside functions too: most are deferred),
    so the set does not depend on what the process has loaded.  The package imports no module by a computed name."""
    import ast
    from pathlib import Path
    root = Path(__file__).resolve().parents[1]                         # the autokernel package

    def source(name):
        parts = name.split(".")
        if parts[0] != root.name:
            return None
        base = root.joinpath(*parts[1:])
        return next((p for p in (base.with_suffix(".py"), base / "__init__.py") if p.is_file()), None)
    seen, todo = set(), [module]
    while todo:
        name = todo.pop()
        path = source(name)
        if path is None or path in seen:
            continue
        seen.add(path)
        package = name.split(".") if path.name == "__init__.py" else name.split(".")[:-1]
        todo.append(".".join(package[:-1] if path.name == "__init__.py" else package))    # (imported with it)
        for node in ast.walk(ast.parse(path.read_bytes())):
            if isinstance(node, ast.Import):
                todo.extend(a.name for a in node.names)
            elif isinstance(node, ast.ImportFrom):
                base = package[:len(package) - node.level + 1] if node.level else []
                target = ".".join(base + ([node.module] if node.module else []))
                todo.append(target)
                todo.extend(f"{target}.{a.name}" for a in node.names)      # (a name may be a submodule)
    return sorted(seen)


def _price_cache_context(m, arch_name, module=__name__):
    """module: the module whose entries the context is of (this one: plan sets; search/providers: priced kappas)"""
    from pathlib import Path
    key = (getattr(m, "name", None), arch_name, module)
    if key not in _CONTEXT:
        h = hashlib.sha1(repr(key[:2]).encode())
        root = Path(__file__).resolve().parents[1]                     # the autokernel package
        # the data: (not codegen/gen: the sources the generator emitted for compiled kernels are its outputs, written
        # whenever a plan runs -- hashing them changed the context, and lost the whole cache, each time a kernel was
        # compiled)
        files = sorted(p for p in root.rglob("*") if p.is_file() and "__pycache__" not in p.parts
                       and p.relative_to(root).parts[:2] != ("codegen", "gen")
                       and p.suffix in (".json", ".jsonl", ".cu", ".cuh", ".h"))
        for p in sorted(_imported_sources(module)) + files:
            h.update(str(p.relative_to(root) if p.is_relative_to(root) else p).encode())
            h.update(p.read_bytes() if p.exists() else b"-")
        for k in ("AK_MACHINE",):
            h.update(f"{k}={os.environ.get(k)}".encode())
        _CONTEXT[key] = h.hexdigest()
    return _CONTEXT[key]


def _price_cache_file(ckey, m, arch_name):
    d = os.environ.get("AK_PRICE_CACHE")
    if not d:
        return None
    name = hashlib.sha1(repr((ckey, _price_cache_context(m, arch_name))).encode()).hexdigest()
    return os.path.join(d, name[:2], name + ".pkl")


def _price_cache_read(path):
    import pickle
    if path is None or not os.path.exists(path):
        return None
    with open(path, "rb") as f:
        return pickle.load(f)


def _price_cache_write(path, plan_set):
    import pickle
    import tempfile
    if path is None or os.path.exists(path):
        return
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=os.path.dirname(path), suffix=".tmp")
    with os.fdopen(fd, "wb") as f:
        pickle.dump(plan_set, f, protocol=pickle.HIGHEST_PROTOCOL)
    os.replace(tmp, path)                                           # whole files only: concurrent writers race harmlessly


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
