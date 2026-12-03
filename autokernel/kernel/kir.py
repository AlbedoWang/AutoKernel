"""Kernel-level IR: the gpu / cta levels of the one decision type and everything derived
from them.

Decisions:  KTiling(level="gpu")  unit dims bx/by/bz (or "p" = persistent tile index) -> (axis, tile);
                                  serial = ((axis, tile), ...) forloop axes outermost first;
                                  spec: order natural|rotated|swizzle, stages
            KTiling(level="cta")  unit "wg" -> (axis, tile): the gpu tile axis split across consumer
                                  warpgroups; spec: pattern coop|pingpong
Derived:    axis roles (grid | serial | whole | split), stage structure + contracts (carried fp32 state:
            sum / max / coupled rescale / pulled finalize factors), split partial states + merge plan,
            operand residency (streamed / smem / register), prologue / epilogue chains, hook switches.
Legality:   L1..L7 of -> Illegal (mesh.ir.Illegal).
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from typing import Optional

from autokernel.mesh.ir import Illegal
from autokernel.kernel.contract import Contract, NotDerivable, Stage, derive_contract, stage_structures
from autokernel.kernel.expr import Cast, Binary, Concat, Const, Expr, Mask, Reduce, Restrict, Tensor, Unary, axes_of, children, mul_chain, mul_factors, refs, struct_key, walk

WHOLE_CAP = 16384              # largest extent an axis may have "whole" in a block
GRID_UNITS = ("bx", "by", "bz")
PERSISTENT_UNIT = "p"
DTYPE_BYTES = {"bf16": 2, "fp16": 2, "fp32": 4, "int32": 4, "int64": 8}
SMEM_BYTES = 227 * 1024        # sm90 dynamic smem per CTA (feasible.py refines from the machine json)


@dataclass(frozen=True)
class Level:
    name: str
    dims: tuple


GPU = Level("gpu", GRID_UNITS)
GPU_P = Level("gpu", (PERSISTENT_UNIT,))
CTA = Level("cta", ("wg",))


@dataclass(frozen=True)
class TileMap:
    unit: str
    axis: str
    tile: int
    dist: str = "block"            # block | cyclic (cyclic only for the persistent unit)


@dataclass(frozen=True)
class KTiling:
    level: str                     # gpu | cta
    op: str                        # KernelGraph.key
    map: tuple = ()                # (TileMap, ...)
    serial: tuple = ()             # ((axis, tile), ...) outermost first
    spec: tuple = ()               # sorted ((key, value), ...): gpu: order, stages, persistent; cta: pattern, consumer_wgs
    accept_partial: tuple = ()     # ((unit, tensor), ...)

    def get(self, k, default=None):
        return dict(self.spec).get(k, default)

    def axis_of(self, unit):
        for t in self.map:
            if t.unit == unit:
                return t
        return None

    def describe(self):
        m = ",".join(f"{t.unit}->{t.axis}:{t.tile}" + ("" if t.dist == "block" else f"[{t.dist}]") for t in self.map) or "-"
        s = ",".join(f"{a}:{t}" for a, t in self.serial) or "-"
        sp = ",".join(f"{k}={v}" for k, v in self.spec)
        return f"{self.level}[{m} | serial {s}" + (f" | {sp}" if sp else "") + "]"


def gpu_tiling(op, grid, serial=(), order="natural", stages=3, persistent=False, gm=1, cluster_m=1):
    """grid: ((axis, tile), ...) assigned to bx, by, bz in order; gm: tile-raster group size (L2 swizzle)"""
    if len(grid) > len(GRID_UNITS):
        raise Illegal(f"{len(grid)} grid axes > {len(GRID_UNITS)} grid units")
    mp = tuple(TileMap(u, a, t) for u, (a, t) in zip(GRID_UNITS, grid))
    spec = dict(order=order, stages=stages, persistent=bool(persistent))
    if gm and gm > 1:
        spec["gm"] = int(gm)
    if cluster_m != 1:
        spec["cluster_m"] = cluster_m
    return KTiling("gpu", op, mp, tuple(serial), tuple(sorted(spec.items())))


def cta_tiling(op, axis=None, tile=None, pattern="coop", consumer_wgs=2):
    mp = (TileMap("wg", axis, tile),) if axis else ()
    return KTiling("cta", op, mp, (), tuple(sorted(dict(pattern=pattern, consumer_wgs=consumer_wgs).items())))


# ----------------------------------------------------------------------------------------------- kernel graph
@dataclass(frozen=True)
class BoundaryTensor:
    name: str
    axes: tuple
    dtype: str = "bf16"
    layout: str = ""               # mesh layout string (fixes the local shape)
    mode: str = "mat"              # mat | stream:<c> | pushed | partials:<k> | remote | lamport


@dataclass
class KernelGraph:
    """a fused cluster as an expression DAG with local axis sizes"""
    key: str
    axes: dict                     # axis -> local size
    order: list                    # global axis order (for the evaluator)
    inputs: dict                   # name -> BoundaryTensor
    outputs: dict                  # name -> Expr
    stats: dict = field(default_factory=dict)      # name -> Expr (requested statistics: lse, rstd)
    dtypes: dict = field(default_factory=dict)     # tensor name -> dtype
    ops: tuple = ()                # the mesh-graph op names it came from
    grouped: Optional[dict] = None  # grouped (expert) contraction: what the kernel task needs (lower_ops.lower_grouped)
    origins: dict = field(default_factory=dict)     # a bound copy of an output axis (_fold_<i>) -> the axis it copies
    numerics_version: int = 0
    point_stores: dict = field(default_factory=dict)  # output -> (scalar int64 index, destination axis, inner stride)
    world: int = 1                 # GPUs of the mesh (the bound of a peer exchange's rank loop)

    @property
    def roots(self):
        d = dict(self.outputs)
        d.update(self.stats)
        return d

    def analysis(self, key, compute):
        """a structural fact of the DAG (independent of any tiling), computed once per graph object: a kernel graph is
        never changed after construction (dataclasses.replace makes a new one, without these entries)"""
        memo = self.__dict__.get("_analysis")
        if memo is None:
            memo = self.__dict__["_analysis"] = {}
        if key not in memo:
            memo[key] = compute()
        return memo[key]

    def __getstate__(self):
        state = dict(self.__dict__)
        state.pop("_analysis", None)          # recomputed on demand (pricing workers return plans by pickling)
        return state

    def nodes(self):
        return list(self.analysis("nodes", lambda: tuple(walk(list(self.roots.values())))))

    def reduces(self):
        return list(self.analysis("reduces", lambda: tuple(n for n in self.nodes() if isinstance(n, Reduce))))

    def reduce_axes(self):
        return {r.axis for r in self.reduces()}

    def spatial_axes(self):
        def compute():
            s = set()
            for e in self.roots.values():
                s |= set(axes_of(e))
            return frozenset(s)
        return set(self.analysis("spatial_axes", compute))

    def struct(self):
        """shape-free structural key of the DAG (variant identity)"""
        memo = {}
        return hashlib.sha1(repr(tuple((n, struct_key(e, memo)) for n, e in sorted(self.roots.items()))).encode()).hexdigest()[:16]

    def canon_key(self, modes=None, body_only=False):
        """names-free key: tensors renamed by first appearance (outputs then stats, in op order), axis sizes,
        input dtypes and boundary modes (modes: extra {tensor: mode} incl. output-side modes such as a push).
        Isomorphic clusters of different layers share it."""
        names = {}
        memo = {}

        def rec(e):
            if e.id in memo:
                return memo[e.id]
            if isinstance(e, Tensor):
                k = ("T", names.setdefault(e.name, f"T{len(names)}"), e.axes)
            elif isinstance(e, Const):
                k = ("C", e.value)
            elif isinstance(e, Binary):
                k = ("B", e.op, rec(e.a), rec(e.b))
            elif isinstance(e, Cast):
                k = ("CAST", e.src_dtype, e.dst_dtype, rec(e.x))
            elif isinstance(e, Unary):
                k = ("U", e.fn, rec(e.x))
            elif isinstance(e, Mask):
                k = ("M", e.row_axis, e.col_axis, e.row_map, e.col_map, e.window, rec(e.x))
            elif isinstance(e, Concat):
                k = ("CAT", e.axis, tuple((a, rec(x)) for a, x in e.parts))
            elif isinstance(e, Restrict):
                k = ("AT", e.axis, e.part, e.offset, rec(e.x))
            else:
                k = ("R", e.op, e.axis, rec(e.x))
            memo[e.id] = k
            return k
        roots = tuple(rec(e) for e in list(self.outputs.values()) + list(self.stats.values()))
        ins = tuple(sorted((names.get(n, n), bt.dtype, "" if body_only else bt.mode) for n, bt in self.inputs.items()))
        if body_only:
            modes = None
        oidx = {n: f"O{i}" for i, n in enumerate(list(self.outputs) + list(self.stats))}
        outm = tuple(sorted((oidx[t], md) for t, md in (modes or {}).items() if t in oidx))
        body = (roots, tuple((a, self.axes[a]) for a in self.order), ins, len(self.outputs), len(self.stats), outm)
        if self.numerics_version:
            body += (self.numerics_version,)
        if self.point_stores:
            body += (tuple((oidx[out], binding) for out, binding in self.point_stores.items()),)
        if self.world != 1:
            body += (("world", self.world),)
        return hashlib.sha1(repr(body).encode()).hexdigest()[:16]

    def canon_names(self):
        """tensor names in canon_key order (leaves by first appearance, then outputs and stats, then the rest of the
        inputs): two graphs with equal canon_key correspond name by name at equal positions"""
        seen, out = set(), []

        def add(n):
            if n not in seen:
                seen.add(n)
                out.append(n)

        def rec(e):
            if e.id in seen:
                return
            seen.add(e.id)
            if isinstance(e, Tensor):
                add(e.name)
            for c in children(e):
                rec(c)
        for e in list(self.outputs.values()) + list(self.stats.values()):
            rec(e)
        for n in list(self.outputs) + list(self.stats):
            add(n)
        for n in sorted(self.inputs):
            add(n)
        return out

    def with_roots(self, roots):
        out = dict(self.outputs)
        st = dict(self.stats)
        for n, e in roots.items():
            (st if n in self.stats else out)[n] = e
        return KernelGraph(self.key, dict(self.axes), list(self.order), dict(self.inputs), out, st, dict(self.dtypes), self.ops,
                           self.grouped, dict(self.origins), self.numerics_version, dict(self.point_stores), self.world)


# ----------------------------------------------------------------------------------------------- derived plan
@dataclass
class Residency:
    kind: str                      # streamed | smem | register | global
    axes: tuple                    # tile axes of the operand
    stages: int = 1

    def __repr__(self):
        return f"{self.kind}({','.join(self.axes)})" + (f"x{self.stages}" if self.kind == "streamed" else "")


@dataclass
class MergePlan:
    """The contract and execution site of a split contraction's partial-state merge."""
    axis: str
    parts: int
    contract: Contract
    site: str = "last_arriver"     # last_arriver | kernel

    def describe(self):
        return f"merge {self.parts} parts of {self.axis} at {self.site}: {self.contract.kinds}"


@dataclass
class KernelPlan:
    kg: KernelGraph
    gpu: KTiling
    cta: KTiling
    roles: dict                    # axis -> grid | serial | whole | split
    stages: list                   # [Stage] with contracts
    split: int = 1
    split_axis: Optional[str] = None
    merge: Optional[MergePlan] = None
    residency: dict = field(default_factory=dict)          # tensor name -> Residency
    prologue: dict = field(default_factory=dict)           # tensor name -> Expr (elementwise on the operand tile)
    epilogue: list = field(default_factory=list)           # finalize factor descriptions
    hooks: frozenset = frozenset()
    lib: Optional[str] = None
    persistent: bool = False
    smem_bytes: int = 0
    ws_bytes: int = 0
    state_bytes: int = 0
    engine: str = "wgmma"          # wgmma | warp (: legal for the general engine's mma.sync only)

    def describe(self):
        st = " | ".join(s.describe() for s in self.stages) or "no-loop"
        rl = ",".join(f"{a}={r}" for a, r in sorted(self.roles.items()))
        return (f"{self.gpu.describe()} {self.cta.describe()} roles({rl}) {st}"
                + (f" split={self.split}@{self.split_axis}" if self.split > 1 else "")
                + (f" merge={self.merge.site}" if self.merge is not None and self.merge.site != "last_arriver" else "")
                + (f" hooks={sorted(self.hooks)}" if self.hooks else "")
                + (f" engine={self.engine}" if self.engine != "wgmma" else ""))

    def key(self):
        body = dict(kg=self.kg.struct(), gpu=self.gpu.describe(), cta=self.cta.describe(), roles=sorted(self.roles.items()),
                    stages=[s.describe() for s in self.stages], split=self.split, hooks=sorted(self.hooks), lib=self.lib)
        if self.engine != "wgmma":
            body["engine"] = self.engine
        if self.merge is not None and self.merge.site != "last_arriver":
            body["merge_site"] = self.merge.site
        return hashlib.sha1(json.dumps(body, sort_keys=True).encode()).hexdigest()[:16]

    def contracts(self):
        out = []
        for s in self.stages:
            out.append(s.contract)
            if s.inner_contract is not None:
                out.append(s.inner_contract)
        return out


# coop: the consumer warpgroups split one CTA tile; coop_pp: the same split with the two warpgroups alternating
# MMA and elementwise work (FA3-style inter-warpgroup pingpong); pingpong: each warpgroup owns a whole tile
# (CUTLASS GEMM pingpong: one warpgroup's epilogue overlaps the other's mainloop)
CTA_PATTERNS = ("coop", "coop_pp", "pingpong")

HOOK_KINDS = ("staged_wait", "ptr_select", "partials", "partial_ws", "carry_in", "carry_out", "count_progress",
              "push_owner", "push_a2a", "lamport", "epoch_barrier", "accumulate",
              "peer_fold", "mc_reduce", "mc_store")       # (search/caps.py: the peer-axis fold, NVLink multicast)
# Hooks that require the KernelPlan itself to choose a persistent grid. The multicast elementwise
# emitter caps its launch separately; KProg multicast and peer folds run after a host-issued barrier.
INKERNEL_WAIT_HOOKS = {"staged_wait", "lamport", "epoch_barrier"}


def derive(kg: KernelGraph, gpu: KTiling, cta: KTiling, hooks=(), stages=None, smem_budget=SMEM_BYTES,
           frozen_params=(), relaxed=False, merge_site="last_arriver") -> KernelPlan:
    """everything a kernel is, given the two tilings.  Raises Illegal (never a code-path error).
    relaxed (the general engine's space): a serial loop may run over an output axis (each iteration
    writes one chunk of the outputs carrying it: Mirage's concat accumulator), an axis may be both reduced and an
    output axis when it is looped, and a dot's B side may carry an elementwise prologue."""
    cache = kg.analysis("axes_of", dict)      # axes_of's memo (node ids are never reused): shared by every derivation
    nodes = kg.nodes()
    reduces = [n for n in nodes if isinstance(n, Reduce)]
    raxes = {r.axis for r in reduces}
    spatial = kg.spatial_axes()
    hooks = frozenset(hooks)
    for h in hooks:
        if h.split(":")[0] not in HOOK_KINDS:
            raise Illegal(f"unknown hook {h}")

    # ---- roles (L1)
    roles = {}
    units = set()
    for t in gpu.map:
        if t.unit in units:
            raise Illegal(f"unit {t.unit} mapped twice")
        units.add(t.unit)
        if t.unit == PERSISTENT_UNIT:
            continue
        if t.axis not in kg.axes:
            raise Illegal(f"{t.axis}: not an axis of the kernel")
        if t.tile <= 0 or kg.axes[t.axis] % t.tile:
            raise Illegal(f"{t.axis}: tile {t.tile} does not divide {kg.axes[t.axis]}")
        roles[t.axis] = "split" if t.axis in raxes else "grid"
    for out in kg.point_stores:
        payload = axes_of(kg.outputs[out], cache)
        if any(t.axis in roles and roles[t.axis] == "grid" and t.tile < kg.axes[t.axis] and t.axis not in payload
               for t in gpu.map):
            raise Illegal(f"{out}: CTA grid would write the same indexed row elements more than once")
    serial_axes = []
    for a, tile in gpu.serial:
        if a not in kg.axes:
            raise Illegal(f"{a}: not an axis of the kernel")
        if a not in raxes and not relaxed:
            raise Illegal(f"{a}: a serial loop must run over a reduction axis")
        if a in serial_axes:
            raise Illegal(f"{a}: looped twice (two-pass structures are stage structures, not two loops)")
        extent = _split_tile(gpu, a) if roles.get(a) == "split" else kg.axes[a]
        if tile <= 0 or extent % tile:
            raise Illegal(f"{a}: serial tile {tile} does not divide {extent}")
        serial_axes.append(a)
        if roles.get(a) != "split":
            roles[a] = "serial"
    for a in kg.axes:
        roles.setdefault(a, "whole")
    # an axis that is both reduced inside the kernel and an axis of an output (a bound name reused as a free
    # one, e.g. attention's head dim d, or e in up+down) must be held whole in the block
    for a in raxes & spatial:
        if roles[a] != "whole" and not (relaxed and roles[a] == "serial"):
            raise Illegal(f"{a}: reduced inside the kernel and an output axis, must be whole (is {roles[a]})")
    whole = [a for a, r in roles.items() if r == "whole"]
    for a in whole:
        if kg.axes[a] > WHOLE_CAP:
            raise Illegal(f"{a}: whole extent {kg.axes[a]} > {WHOLE_CAP}")
    _check_cta(cta, roles, gpu)        # (it reads only the final roles and the two tilings: checked before the rest)
    persistent = bool(gpu.get("persistent", False)) or any(t.unit == PERSISTENT_UNIT for t in gpu.map)

    # ---- split (L3)
    split_axes = [a for a, r in roles.items() if r == "split"]
    if len(split_axes) > 1:
        raise Illegal("at most one split axis")
    split, split_axis = 1, None
    if split_axes:
        split_axis = split_axes[0]
        part = _split_tile(gpu, split_axis)
        split = kg.axes[split_axis] // part
        if split < 2:
            raise Illegal("split needs >= 2 parts")
        ser = dict(gpu.serial).get(split_axis)
        if ser is not None and part // ser < 2:
            raise Illegal("a split part must hold >= 2 serial tiles")
        if ser is None and part > WHOLE_CAP:
            raise Illegal("split part too large to hold whole")

    # ---- stage structure + contracts (L2)
    loop_roles = {a: ("serial" if roles[a] in ("serial", "split") else roles[a]) for a in roles}
    looped = [r for r in reduces if loop_roles[r.axis] == "serial"]
    if stages is None:
        found = None
        for st in stage_structures(reduces, loop_roles, cache):
            found = st
            break                              # the first legal structure: one stage per axis when derivable
        if found is None:
            raise Illegal("no derivable stage structure for the serial reductions")
        stages = found
    else:
        for s in stages:
            if s.contract is None:
                try:
                    s.contract = derive_contract(s.top, s.axis, cache=cache)
                    if s.inner:
                        s.inner_contract = derive_contract(s.inner, s.inner_axis, cache=cache)
                except NotDerivable as e:
                    raise Illegal(str(e))
    staged = {r.id for s in stages for r in s.top + s.inner}
    for r in looped:
        if r.id not in staged:
            raise Illegal(f"reduce {r} over serial axis {r.axis} is in no stage")
    if split_axis is not None:
        split_reds = [r for r in reduces if r.axis == split_axis]
        axes_in_stage = {s.axis for s in stages} | {s.inner_axis for s in stages if s.inner_axis}
        if split_axis not in axes_in_stage:
            try:
                derive_contract(split_reds, split_axis, cache=cache)
            except NotDerivable as e:
                raise Illegal(f"split over {split_axis} not mergeable: {e}")
    if split_axis is not None:
        # L3: every reduce over the split axis is folded in exactly one contract
        in_stages = [s for s in stages if s.axis == split_axis]
        try:
            # (the split axis may be only a stage's inner axis: its merge is derived here, and may not exist)
            c = in_stages[0].contract if in_stages else derive_contract([r for r in reduces if r.axis == split_axis], split_axis, cache=cache)
        except NotDerivable as e:
            raise Illegal(f"split over {split_axis} not mergeable: {e}")
        if merge_site not in ("last_arriver", "kernel"):
            raise Illegal(f"unknown split merge site {merge_site}")
        merge = MergePlan(split_axis, split, c, merge_site)
    else:
        if merge_site != "last_arriver":
            raise Illegal("a separate merge kernel needs a split")
        merge = None

    # ---- whole-axis reductions must not consume running state (they are evaluated in-block, fine)
    # ---- dots: the MMA-shaped contractions, their two operands and the elementwise prologues attached to them
    dots = kg.analysis(("dot_operands", frozenset(frozen_params)),
                       lambda: tuple(_dot_operands(fs, r, cache, frozen_params) for fs, r in _dots(kg, cache)))
    dot_tensor_names = kg.analysis(("dot_tensor_names", frozenset(frozen_params)),
                                   lambda: frozenset().union(*(_tensor_names(d["A"]) | _tensor_names(d["B"]) for d in dots)))
    # ---- residency (derived)
    residency = {}
    for name, bt in kg.inputs.items():
        ax = tuple(bt.axes)
        if any(roles.get(a) in ("serial",) for a in ax) or (split_axis in ax and dict(gpu.serial).get(split_axis) is not None):
            residency[name] = Residency("streamed", ax, int(gpu.get("stages", 3)))
        elif stages and name in dot_tensor_names:
            residency[name] = Residency("smem", ax)
        else:
            residency[name] = Residency("register", ax)
    # ---- prologue chains (A side only unless the factor can be folded into a frozen weight)
    prologue = {}
    for d in dots:
        if d["pro_A"]:
            prologue[d["A_name"]] = d["pro_A"]
        if d["pro_B"]:
            if not d["B_frozen"] and not relaxed:
                raise Illegal("prologue on the B side of a dot")
            prologue[d["B_name"]] = d["pro_B"]
    epilogue = []
    for r, f in _invariant_factors(kg, cache):
        epilogue.append(("scale", f"a{r.id}", f))
    for c in ([s.contract for s in stages] + [s.inner_contract for s in stages if s.inner_contract]):
        for a in c.accs:
            for f in a.pulled:
                epilogue.append(("pulled", a.name, f))
            if a.norm is not None:
                epilogue.append(("rescale_norm", a.name, a.norm.name))

    # ---- hooks (L6, incompatibilities)
    hk = {h.split(":")[0] for h in hooks}
    if hk & INKERNEL_WAIT_HOOKS and not persistent:
        raise Illegal("an in-kernel wait needs a persistent grid")
    if "staged_wait" in hk and gpu.get("order") != "rotated":
        raise Illegal("staged_wait needs rotated tile order (own rows first)")
    if "partial_ws" in hk and split == 1:
        raise Illegal("partial_ws without a split")
    if split > 1 and "partial_ws" not in hk:
        hooks = hooks | {"partial_ws"}
        hk.add("partial_ws")
    if "push_owner" in hk and "partial_ws" in hk:
        raise Illegal("push_owner x partial_ws: merge first (no peer fp32 atomics)")

    # ---- bytes
    # residency legality: the operands must fit with a single pipeline stage (the pipeline depth itself is a
    # feasibility question for feasible.py); smem_bytes records the configured depth
    smem, smem_min = _residency_smem(kg, gpu, roles, residency)
    if smem_min > smem_budget:
        raise Illegal(f"smem {smem_min} > budget {smem_budget} even with one stage")
    state_elems = 0
    for c in ([s.contract for s in stages] + [s.inner_contract for s in stages if s.inner_contract]):
        for a in c.accs:
            el = 1
            for ax in axes_of(a.node, cache):
                el *= _tile_extent(gpu, roles, kg, ax)
            state_elems += el
    ws = 0
    if split > 1 and merge is not None:
        # fp32 partial states of every output tile, for every split part
        ws = split * 4 * sum(_state_elems(a, gpu, roles, kg, cache) for a in merge.contract.accs) * _grid_tiles(gpu, roles, kg, spatial)
    plan = KernelPlan(kg, gpu, cta, roles, stages, split, split_axis, merge, residency, prologue, epilogue,
                      frozenset(hooks), None, persistent, smem, ws, state_elems * 4)
    return plan


def _residency_smem(kg, gpu, roles, residency):
    """Full pipeline and one-stage shared-memory estimates for the legacy operand tiles."""
    smem = minimum = 0
    for name, r in residency.items():
        if r.kind not in ("streamed", "smem"):
            continue
        dtype = kg.dtypes.get(name, kg.inputs[name].dtype if name in kg.inputs else "bf16")
        tile = DTYPE_BYTES.get(dtype, 2)
        for a in r.axes:
            tile *= _tile_extent(gpu, roles, kg, a)
        smem += tile * (r.stages if r.kind == "streamed" else 1)
        minimum += tile
    return smem, minimum


def _split_tile(gpu, axis):
    for t in gpu.map:
        if t.axis == axis:
            return t.tile
    raise Illegal(f"{axis} not grid-mapped")


def _tile_extent(gpu, roles, kg, a):
    """elements of axis a inside one CTA tile (the serial tile for looped axes, the whole extent otherwise)"""
    r = roles.get(a, "whole")
    if r == "grid":
        return _grid_tile(gpu, a)
    if r == "split":
        ser = dict(gpu.serial).get(a)
        return ser if ser is not None else _split_tile(gpu, a)
    if r == "serial":
        return dict(gpu.serial)[a]
    return kg.axes[a]


def _grid_tile(gpu, a):
    for t in gpu.map:
        if t.axis == a:
            return t.tile
    return 1


def _grid_tiles(gpu, roles, kg, spatial):
    n = 1
    for a in spatial:
        if roles.get(a) == "grid":
            n *= kg.axes[a] // _grid_tile(gpu, a)
    return n


def _state_elems(acc, gpu, roles, kg, cache):
    el = 1
    for ax in axes_of(acc.node, cache):
        el *= _tile_extent(gpu, roles, kg, ax)
    return el


def _dots(kg, cache, prefer_m=None):
    """(operand factors, reduce) of every MMA-shaped contraction: a sum-reduce whose operand has >= 2 factors
    carrying the reduce axis that split into a row side and a column side (a self-product such as sum_e x*x,
    or a matrix-vector product, is a CUDA-core reduction, not a dot)"""
    return list(kg.analysis(("dots", prefer_m), lambda: tuple(_find_dots(kg, cache, prefer_m))))


def _find_dots(kg, cache, prefer_m):
    out = []
    for r in kg.reduces():
        if r.op != "sum":
            continue
        fs = [f for f in mul_factors(r.x) if not isinstance(f, Const)]
        if len(fs) < 2:
            continue
        with_axis = [f for f in fs if r.axis in axes_of(f, cache)]
        if len(with_axis) < 2:
            continue
        try:
            d = _dot_operands(with_axis, r, cache, prefer_m=prefer_m)
        except Illegal:
            continue
        exA = set(axes_of(d["A"], cache)) - {r.axis}
        exB = set(axes_of(d["B"], cache)) - {r.axis}
        if not (exA - exB) or not (exB - exA):
            continue
        out.append((with_axis, r))
    return out


def _invariant_factors(kg, cache):
    """(reduce, factor) for factors of a sum-reduce's operand that do not carry the reduce axis and reference
    no reduce: applied once in the epilogue instead of per element (sum_k f x = f sum_k x)"""
    return list(kg.analysis("invariant_factors", lambda: tuple(_find_invariant_factors(kg, cache))))


def _find_invariant_factors(kg, cache):
    out = []
    rids = {r.id for r in kg.reduces()}
    for r in kg.reduces():
        if r.op != "sum":
            continue
        for f in mul_factors(r.x):
            if isinstance(f, Const) or r.axis in axes_of(f, cache) or refs(f, rids):
                continue
            out.append((r, f))
    return out


def _tensor_names(e):
    return {n.name for n in walk(e) if isinstance(n, Tensor)}


def _dot_operands(factors, red, cache, frozen_params=(), prefer_m=None):
    """split the factors of a contraction over red.axis into the two MMA operands A and B (the factors with
    axes beyond the contraction define the sides; a factor whose axes fit one side is that side's
    elementwise prologue).  Raises Illegal for a >2-operand contraction."""
    k = red.axis
    sides = []                                     # [(extra axes frozenset, [factors])]
    loose = []
    for f in factors:
        extra = frozenset(axes_of(f, cache)) - {k}
        if not extra:
            loose.append(f)
            continue
        placed = False
        for ex, fl in sides:
            if extra <= ex or ex <= extra:
                fl.append(f)
                placed = True
                break
        if not placed:
            sides.append((extra, [f]))
    if len(sides) == 1:                            # a single-operand contraction (e.g. sum_e x*x): A only
        sides.append((frozenset(), []))
    if len(sides) > 2:
        raise Illegal(f"contraction over {k} with {len(sides)} operand sides (not an MMA)")
    # operand roles are a free choice (C or its transpose is stored): the side that is *computed* (more than
    # one factor, or a non-tensor factor, or the loose k-only factors) becomes A, the register operand of an
    # RS-WGMMA; B must be a plain tile from smem.  Ties: deterministic by axis names.
    def computed(fl, with_loose):
        fl2 = fl + (loose if with_loose else [])
        return len(fl2) > 1 or any(not isinstance(f, Tensor) for f in fl2)
    sides.sort(key=lambda s: sorted(s[0]))
    c0 = computed(sides[0][1], True)
    c1 = computed(sides[1][1], True)
    if c1 and not c0:
        sides = [sides[1], sides[0]]
    elif c0 == c1 and prefer_m is not None and prefer_m in sides[1][0] and prefer_m not in sides[0][0]:
        sides = [sides[1], sides[0]]               # the warpgroup-split (or first grid) axis is the M side
    (exA, fA), (exB, fB) = sides[0], sides[1]
    fA = fA + loose

    def main_and_pro(fl):
        ts = [f for f in fl if isinstance(f, Tensor)]
        main = ts[0] if ts else (fl[0] if fl else None)
        pro = [f for f in fl if f is not main]
        return main, pro
    mainA, proA = main_and_pro(fA)
    mainB, proB = main_and_pro(fB)
    nameA = mainA.name if isinstance(mainA, Tensor) else ("+".join(sorted(_tensor_names(mainA))) if mainA is not None else "A")
    nameB = mainB.name if isinstance(mainB, Tensor) else ("+".join(sorted(_tensor_names(mainB))) if mainB is not None else "B")
    b_frozen = all(n in frozen_params for f in proB for n in _tensor_names(f)) and bool(proB)
    return dict(reduce=red, A=mul_chain(fA) if fA else Const(1.0), B=mul_chain(fB) if fB else Const(1.0),
                A_name=nameA, B_name=nameB, pro_A=proA, pro_B=proB, B_frozen=b_frozen)


def _check_cta(cta: KTiling, roles, gpu: KTiling):
    for t in cta.map:
        if t.unit != "wg":
            raise Illegal(f"cta unit {t.unit}")
        if roles.get(t.axis) != "grid":
            raise Illegal(f"cta tiling must split a grid axis ({t.axis} is {roles.get(t.axis)})")
        g = _grid_tile(gpu, t.axis)
        if t.tile <= 0 or g % t.tile:
            raise Illegal(f"cta tile {t.tile} does not divide the gpu tile {g}")
        if t.tile % 64:
            raise Illegal("sm90 wgmma: 64 rows per warpgroup")
    wgs = int(cta.get("consumer_wgs", 1))
    if wgs not in (1, 2):
        raise Illegal("consumer warpgroups: 1 or 2")
    if cta.get("pattern", "coop") not in CTA_PATTERNS:
        raise Illegal("cta pattern")
    if cta.get("pattern") == "coop_pp" and wgs != 2:
        raise Illegal("coop_pp alternates two warpgroups")


