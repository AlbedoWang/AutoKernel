"""Resolve task placement, layout, group membership and inter-rank synchronization."""
from collections import Counter, defaultdict

import torch

from autokernel.compiler.artifacts import schedule_fields
from autokernel.compiler.cost import Blocks, ScheduledGraph, _boundary_deps
from autokernel.compiler.frontend import Region
from autokernel.compiler.ir.geometry import intersect, make_box, project
from autokernel.compiler.ir.signature import CONTRACTING
from autokernel.compiler.ir.tasks import Compute, Merge, TaskGraph
from autokernel.compiler.physical.layout import Layout, Replay
from autokernel.compiler.topology import WORLD


class PhysicalPlan:
    """A rank's storage and launch decisions. No device buffers or process groups."""

    @classmethod
    def from_run(cls, run: ScheduledGraph):
        """Replay a priced candidate with the same group and node fields used by the loader."""
        return cls(run.case, run.plan, schedule_fields(run), run.blocks, 0, run.mesh.world)

    def __init__(self, case: Region, plan: TaskGraph, s1, blocks: Blocks, rank: int, world: int):
        from autokernel.runtime.expression import TORCH_DT
        self.case, self.g, self.plan, self.s1, self.blocks = case, case.g, plan, s1, blocks
        self.rank, self.world = rank, world
        g = self.g
        self.rp = Replay(case, plan)
        self.dtypes = {t: TORCH_DT[g.tensors[t].dtype] for t in g.tensors}
        self.partial_outputs = defaultdict(dict)
        self.fused, internal = self.fused_groups()
        self.L = Layout(case, plan, self.rp, self.dtypes, internal)
        self.static = self.L
        for i, tk in enumerate(plan.tasks):        # partial buffers, plan order (the same offsets on every rank)
            for p in self.rp.writes[i]:
                if p.cov is None:
                    continue
                if isinstance(tk, Merge):           # folded in place into the accumulator
                    p.buf = self.rp.base(i).buf
                    continue
                op, out = self.rp.producer(p.tensor)
                if out in op.stats:
                    if out in self.blocks.live:
                        p.buf = self.L.state(p, [(p.tensor, torch.float32)])
                elif self.blocks._lse(op, out, p.cov):
                    stat = next(o for o in op.outputs if o in op.stats)
                    p.buf = self.L.state(p, [(p.tensor, torch.float32), (case.class_of[stat], torch.float32)])
                else:
                    p.buf = self.L.state(p, [(p.tensor, self.dtypes[p.tensor])])
        # Only a terminal, rank-local fold may consume a private receive buffer.
        self.local_folds = set()
        if world > WORLD:
            other = set()
            for j, reads in self.rp.reads.items():
                local = isinstance(plan.tasks[j], Merge) and self.rp.writes[j][0].cov is None
                for p, _ in reads:
                    if p.received and p.cov is not None:
                        (self.local_folds if local else other).add(p.maker)
            self.local_folds.difference_update(other)
        self.check_deps()
        self.replica_moves = {i for gr in s1["groups"] if gr["chosen"] == "ce" and "nccl:all-reduce" in gr["options"]
                              for i in gr["moves"]}
        # every member set of the plan's NCCL collectives: its group, made here on every rank in one sorted order
        self.groups = sorted({tuple(sorted(gr["members"])) for gr in s1["groups"] if gr["chosen"].startswith("nccl:")})

    def fused_groups(self):
        """S1's compute nodes of several tasks: {node: (members in replay order, external input keys [(tensor, need
        box)], external output keys [(tensor, box)], per member dict(reads, writes, classes))} and the ids of the
        group-internal pieces (values pieces every reader of which is a member of their maker's node and that no plan
        output meets).  Every member: a Compute of a contraction-free op, distinct ops, complete values or
        externally merged additive outputs held in the ordinary partial buffers"""
        g, plan, rp = self.g, self.plan, self.rp
        readers = defaultdict(set)
        for i in range(len(plan.tasks)):
            for p, _ in rp.reads[i]:
                readers[id(p)].add(i)
        outs = defaultdict(list)
        for t, places in plan.outputs.items():
            for dev, box in places:
                outs[(dev, t)].append(make_box(g, dict(box.ranges)))
        fused, internal = {}, set()
        for k, nd in enumerate(self.s1["nodes"]):
            if nd["kind"] != "compute" or len(nd["tasks"]) < 2:
                continue
            if self.world > WORLD and all(g.op_by_name(plan.tasks[j].op).kind == "einsum" for j in nd["tasks"]):
                continue  # matrix products are realized directly by the training stack
            members = sorted(nd["tasks"], key=lambda i: (plan.tasks[i].step, i))
            mset = set(members)
            for i in members:
                c = plan.tasks[i]
                if not isinstance(c, Compute) or g.op_by_name(c.op).kind in CONTRACTING:
                    raise NotImplementedError(f"node {nd['name']}: task {i} is not a contraction-free compute")
                op = g.op_by_name(c.op)
                for out, piece in zip(op.outputs, rp.writes[i], strict=True):
                    if piece.cov is None:
                        continue
                    if readers[id(piece)] & mset or not self.blocks.summed(op, out, piece.cov):
                        raise NotImplementedError(f"node {k}: partial requires an external sum")
                    key = piece.tensor, piece.box
                    if key in self.partial_outputs[k]:
                        raise ValueError(f"node {k}: duplicate output region")
                    self.partial_outputs[k][key] = piece
            if len({plan.tasks[i].op for i in members}) != len(members):
                raise NotImplementedError(f"node {nd['name']}: several blocks of one op")
            for i in members:
                for p in rp.writes[i]:
                    if p.cov is None and readers[id(p)] <= mset and not any(intersect(g, p.box, b) is not None
                                                          for b in outs[(p.dev, p.tensor)]):
                        internal.add(id(p))
            ext_in, ext_out, meta = [], [], []
            for i in members:
                c = plan.tasks[i]
                op = g.op_by_name(c.op)
                reads = {}
                for t in dict.fromkeys(op.inputs):
                    reads[t] = need = project(g, op, c.region, t)
                    pieces = [p for p, _ in rp.reads[i] if p.tensor == t]
                    inner = [p for p in pieces if p.maker in mset]
                    if inner and len(inner) != len(pieces):
                        raise NotImplementedError(f"node {nd['name']}: task {i} reads {t} partly from the group")
                    if not inner and (t, need) not in ext_in:
                        ext_in.append((t, need))
                writes = dict(zip(op.outputs, rp.writes[i]))
                ext_out += [(p.tensor, p.box) for p in writes.values() if id(p) not in internal]
                meta.append(dict(reads=reads, writes={o: p.box for o, p in writes.items()},
                                 classes={o: p.tensor for o, p in writes.items()}))
            fused[k] = (members, ext_in, ext_out, meta)
        return fused, internal

    # ---- dependences: the replay against S1's nodes
    def check_deps(self):
        nodes = self.s1["nodes"]
        self.node_of = {i: k for k, nd in enumerate(nodes) for i in nd["tasks"]}
        if sorted(self.node_of) != list(range(len(self.plan.tasks))) or \
                sum(len(nd["tasks"]) for nd in nodes) != len(self.plan.tasks):
            raise ValueError("S1's nodes do not hold every plan task exactly once")
        mine = defaultdict(set)
        for i in range(len(self.plan.tasks)):
            k = self.node_of[i]
            for p, _ in self.rp.reads[i]:
                if p.maker is not None and self.node_of[p.maker] != k:
                    mine[k].add(self.node_of[p.maker])
        if self.case.paired:
            for k, deps in _boundary_deps(self.case, self.plan, self.node_of, nodes, "X1", "dX1").items():
                mine[k].update(deps)
        bad = [k for k, nd in enumerate(nodes) if set(nd["deps"]) != mine[k]]
        if bad:
            nd = nodes[bad[0]]
            raise ValueError(f"{len(bad)} nodes' dependences differ from S1's, e.g. node {bad[0]} {nd['name']}: "
                             f"S1 {sorted(nd['deps'])}, replay {sorted(mine[bad[0]])}")
        self.deps = mine

    # ---- this rank's schedule
    def _remote_edges(self):
        """One cross-rank dependency before per-launch flag batching."""
        nodes = self.s1["nodes"]
        # A peer copy pulls from the writer's rank, even when both ranks participated in the collective.
        # A collective waits locally for the operands of all its members through their PG launches.
        for k, nd in enumerate(nodes):
            ranks = {d for e, d in nd["res"] if e != "copy_src"}
            for p in sorted(self.deps[k]):
                writers = {d for e, d in nodes[p]["res"] if e != "copy_src"}
                if nd["kind"] == "ce" and nodes[p]["kind"] == "nccl":
                    src = self.plan.tasks[nd["tasks"][0]].src
                    if src in writers:
                        writers = {src}
                if writers & ranks:
                    continue
                src, dst = min(writers), min(ranks)
                yield k, p, src, dst

    def schedule(self, local_world: int):
        """Assign flags and produce a legal submission order on this rank."""
        nodes, r = self.s1["nodes"], self.rank
        q = {e: sorted((k for k, nd in enumerate(nodes) if [e, r] in nd["res"]), key=lambda k: nodes[k]["order"])
             for e in ("compute", "copy", "nccl")}
        self.consumers = defaultdict(set)
        self.remote = defaultdict(set)
        per_dev, self.flag_of = Counter(), {}
        for k, p, src, dst in self._remote_edges():
            if src // local_world != dst // local_world:
                raise ValueError(("remote flag dependency", k, p, src, dst))
            key = dst, p, src
            if key not in self.flag_of:
                self.flag_of[key] = per_dev[dst]
                per_dev[dst] += 1
            if r == src:
                self.consumers[p].add(dst)
            if r == dst:
                self.remote[k].add(self.flag_of[key])
        self.nflags = max(per_dev.values(), default=0) + 1
        self.queues = q
        self.engine = {k: e for e in q for k in q[e]}
        pos, issued, order = {e: 0 for e in q}, set(), []
        while any(pos[e] < len(q[e]) for e in q):
            ready = []
            for e in q:
                if pos[e] < len(q[e]):
                    k = q[e][pos[e]]
                    if all(p in issued for p in self.deps[k] if self.local(p) and self.engine[p] != e):
                        ready.append((nodes[k]["start"], nodes[k]["order"], e, k))
            if not ready:
                raise ValueError("the queues of this device wait for each other")
            _, _, e, k = min(ready)
            order.append((e, k))
            issued.add(k)
            pos[e] += 1
        self.order = order

    def local(self, p):
        return p in self.engine
