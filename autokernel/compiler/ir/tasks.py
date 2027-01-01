"""The instance-level plan of the IR study: the formalization's P = (G', W, pi, tau, kappa, mu, merge plan) written out
for one concrete (small) instance, as the common target every candidate IR (A-E, and IR-0) lowers to.

A plan is a list of tasks on the devices of a mesh, each at an integer logical time `step`.  Devices are 0..W-1; a mesh
of dims ((name, size), ...) numbers them in mixed radix, dims[0] most significant (as autokernel.mesh.ir.Mesh).

Names: a plan names tensors by their class -- the names ops read in Case.g (an op writes its class through its own
output tensor; Case.class_of maps one to the other).  G': Plan.choice overrides Case.choice; Plan.choice[class] may
name the class's resident parameter; an op may be computed only when it is chosen for every class it writes.

Data model -- what a device holds: pieces.  A piece is (tensor, box, coverage):
  box       the tensor region it covers: a Box over the tensor's leaf axes (composite storage axes split into their
            parts: cases.leaves), with the op's rename applied where a consumer reads it
  coverage  None: final values.  Otherwise a partial result: the region of reduction-axis ranges of the producing op
            whose contributions it holds -- a Box, or a tuple of disjoint Boxes when the union is not a box (a ring
            over a composite contraction axis) -- as a partial sum, a partial max, or the raw state of a derived
            contract such as online softmax (autokernel.kernel.contract / mesh.partial.partial_contract).
            Contributions the op's mask removes entirely (causal blocks whose keys all follow every query of the box)
            need no Compute: a coverage is complete when it covers every contribution the mask keeps.  A Compute
            writes values only when its region spans the contract axes; a partial that is complete under the mask
            becomes values through a Merge (one that folds that single piece is enough).

Tasks (all frozen dataclasses below):
  Compute(dev, op, region, step, kernel)
      evaluates op restricted to `region`, a Box over op.iter_axes (contract axes included).  It reads, for every input
      t, the projection of region onto t's axes (op.spec["rename"] applied): that box must be covered by value pieces
      (coverage None) present on dev before `step`.  It writes, for every output o, a piece over the projection of
      region onto o's axes, with coverage = the region's ranges of the op's contract axes of o (None when the region
      spans every contract axis of o completely).
  Move(tensor, box, src, dst, step, via, coverage)
      copies a sub-box of a piece from src to dst: values (coverage None) over any box the source's value pieces
      cover, or a sub-box of the one partial piece with exactly that coverage.  The source must hold it at the end of
      step - 1; dst holds it from the end of `step` (a move overlaps the computes of its own step: double buffering).
      via is descriptive only: "collective:<kind>", "p2p", "in_kernel:<kernel>".
  Merge(dev, tensor, box, step, kernel)
      folds the partial pieces of tensor on dev whose box contains `box`, restricted to it; their coverages must be
      pairwise disjoint (else V1); the result's coverage is their union; the folded parts are consumed, the rest of
      each piece stays partial; a complete coverage becomes values.  Sum contracts add; max takes the max; derived
      contracts fold their states (kernel.contract.fold_states) and finalize when complete.

Order inside one step: moves read what was present at the end of the previous step and deliver at the end of their
step; a device runs its computes and merges of one step in list order, each seeing the end of the previous step plus
what the device's earlier tasks of the same step wrote.

Memory (V3, bookkeeping): a piece lives from its creation to its last read; inputs and output pieces live throughout.

kernel: a launch id (unique per device).  Tasks of one device with the same id are one kernel launch: intermediates
between them stay on chip, a move with via "in_kernel:<id>" is issued by that kernel, and a kernel whose tasks span
several steps carries its state across them (e.g. a ring step loop with the accumulator kept in the kernel).  The
semantic check does not price anything; kernel ids feed the structural signature and the "needs a generated kernel
with a contraction / carried state" flag of the study.

Initial residency (inputs) and required final residency (outputs): Plan.inputs / Plan.outputs, tensor -> list of
(dev, Box).  Parameters (weights) are inputs too: a plan states where each weight block starts.

"""
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class Box:
    """per axis a tuple of disjoint half-open intervals, sorted by axis name; an axis absent = its full range"""
    ranges: tuple = ()                # ((axis, ((lo, hi), ...)), ...)

    @staticmethod
    def of(**axes):
        """Box.of(s=[(0, 64)], e=[(0, 32), (96, 128)])"""
        return Box(tuple(sorted((a, tuple(sorted((int(lo), int(hi)) for lo, hi in iv))) for a, iv in axes.items())))

    def get(self, axis):
        for a, iv in self.ranges:
            if a == axis:
                return iv
        return None


@dataclass(frozen=True)
class Compute:
    dev: int
    op: str
    region: Box
    step: int
    kernel: str


@dataclass(frozen=True)
class Move:
    tensor: str
    box: Box
    src: int
    dst: int
    step: int
    via: str = "p2p"
    coverage: Box | tuple | None = None          # None: values; a Box or a tuple of disjoint Boxes: a partial


@dataclass(frozen=True)
class Merge:
    dev: int
    tensor: str
    box: Box
    step: int
    kernel: str


@dataclass
class Plan:
    case: str                         # "C2" | "C3" | "C4"
    mesh: tuple                       # ((name, size), ...): ((u, 8),) | ((a, 2), (b, 4)) | ((a, 4), (b, 2))
    tasks: list = field(default_factory=list)
    inputs: dict = field(default_factory=dict)    # tensor -> [(dev, Box)]
    outputs: dict = field(default_factory=dict)   # tensor -> [(dev, Box)]
    choice: dict = field(default_factory=dict)    # e-graph class -> chosen op (G')
    name: str = ""                    # free text: which IR / pattern produced it


def leaves(g, t):
    """the leaf axes of tensor t in storage order (composite axes split into their parts): the axes of its Boxes"""
    return tuple(p for a in g.tensors[t].axes for p in g.leaf_axes(a))
