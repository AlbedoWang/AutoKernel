"""Kernel program IR: what one CTA executes for one tile of a KernelPlan, as statements over
named-axis typed values. Produced by kernel/lower_plan.py and consumed by the CUDA emitter.

A value's shape follows its axes and the context: inside a stage body the stage axis (and an enclosing stage's axis)
has the serial tile extent ("chunk"), every other axis its tile extent (grid tile, split part, or whole).

Statements (TStmt.op):
  LOAD   out <- the tile / chunk of an input tensor                   attr: tensor, axes (logical axes in storage order), mover
         a restricted input also specifies storage axes, part, and offset of that part in storage
  WAIT   await the StepProgram copies covering this tile's row span  attr: tensor, axis, event ("copy")
  EW     out <- f(args) elementwise, broadcast by axis names          attr: fn (unary fn | binary op | "mask"), const
  RED    out <- reduce over one axis held in the tile                 attr: op (sum | max), along
  MMA    out <- sum_k A * B over the contraction axis k               attr: k
  FOLD   a state field absorbs this chunk's value                     attr: field, kind (max | sum), coupled, g
  LOOP   run a nested stage (an inner serial loop)                    attr: stage
  STORE  an output tile <- value                                      attr: tensor, axes, storage, mover
  SIGNAL publish completion of the stored row span                    attr: tensor, storage, mover, event ("progress")
"""
from __future__ import annotations

from dataclasses import dataclass, field

INF = float("inf")


@dataclass(frozen=True)
class TVal:
    name: str
    kind: str                      # smem (a loaded operand tile) | frag (computed, fp32) | field (carried state)
    axes: tuple                    # kernel axes, in the kernel graph's axis order
    dtype: str = "fp32"             # value precision; integer indices remain integer through loads and views


@dataclass
class TStmt:
    op: str
    out: TVal
    args: tuple = ()
    attr: dict = field(default_factory=dict)

    def describe(self):
        a = ", ".join(x.name for x in self.args)
        at = {k: (v if not isinstance(v, TStage) else f"<stage {v.axis}>") for k, v in self.attr.items() if k not in ("node",)}
        o = f"{self.out.name}[{','.join(self.out.axes)}] = " if self.out is not None else ""
        return f"{o}{self.op}({a}) {at}"


@dataclass
class Field:
    """one accumulator of a contract: a carried fp32 state"""
    name: str
    kind: str                      # sum | max
    axes: tuple                    # the tile axes it spans (the reduce node's axes)
    init: float
    norm: str = ""                 # coupled sum: the max field it is rescaled with
    g: str = ""                    # its homomorphism (exp | exp2)


@dataclass
class TStage:
    axis: str                      # the serial loop axis
    tile: int                      # elements per iteration
    extent: int                    # elements the loop covers (the axis' tile extent: whole, or one split part)
    fields: list                   # [Field]
    body: list                     # [TStmt] one iteration
    post: list                     # [TStmt] after the loop: finalize (pulled factors)
    finals: dict                   # reduce node id -> TVal of its final value (fields or post results)
    contract: object = None        # kernel.contract.Contract (merge semantics of a split)
    pipeline: int = 1              # requested number of shared operand slots in a selected contraction
    pre: list = field(default_factory=list)   # initial field loads from carried state, outside the loop


@dataclass(frozen=True)
class IndexedAxis:
    """A packed row axis whose per-group bounds come from the runtime ends and counts tables."""
    axis: str
    group: str                     # logical batch axis selecting a group in those tables


@dataclass
class KProg:
    kg: object                     # KernelGraph (sizes, inputs, outputs, axis order)
    grid: list                     # [(axis, tile)] the CTA grid (a split axis: tile = one part)
    split: tuple                   # (axis, parts) or None
    ext: dict                      # axis -> tile extent outside every loop
    stages: list                   # [TStage] in order
    epi: list                      # [TStmt] after the stages (outputs)
    resident: list = field(default_factory=list)       # input names loaded once per tile (no loop axis)
    streams: dict = field(default_factory=dict)         # stage axis -> input names loaded per iteration
    nvals: int = 0
    persistent: bool = False        # bounded CTA grid; each CTA walks units with gridDim.x stride
    cta: object = None              # selected CTA tiling; None is the legacy 128-thread cooperative body
    raster: str = "natural"
    gm: int = 1                     # grouped raster along the first grid axis, remaining axes are batch axes
    indexed: IndexedAxis | None = None
    merge_site: str = "last_arriver"
    cluster_m: int = 1             # T1 CTAs sharing the B operand along the M tile axis

    def describe(self):
        out = [f"grid {self.grid} split {self.split} ext {self.ext}"]
        if self.split:
            out.append(f" merge {self.merge_site}")
        if self.cluster_m > 1:
            out.append(f" cluster_m {self.cluster_m}")
        if self.indexed is not None:
            out.append(f" indexed {self.indexed.axis} by {self.indexed.group}")
        for s in self.stages:
            out.append(f" stage {s.axis}:{s.tile}/{s.extent} fields {[f.name + ':' + f.kind for f in s.fields]}")
            out += ["   pre " + st.describe() for st in s.pre]
            out += ["   " + st.describe() for st in s.body]
            out += ["   post " + st.describe() for st in s.post]
        out += [" epi " + st.describe() for st in self.epi]
        return "\n".join(out)

    def all_stmts(self):
        def rec(stmts):
            for st in stmts:
                yield st
                if st.op == "LOOP":
                    yield from rec(st.attr["stage"].pre)
                    yield from rec(st.attr["stage"].body)
                    yield from rec(st.attr["stage"].post)
        for s in self.stages:
            yield from rec(s.pre)
            yield from rec(s.body)
            yield from rec(s.post)
        yield from rec(self.epi)


TProg = KProg                      # existing tile-program callers share the same IR
