"""Plan interchange: what the interpreter executes.  Rank-agnostic; buffers carry live
ranges in segments so the static allocator and the solver's memory rows agree by construction."""
from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field


@dataclass
class Buffer:
    id: str
    shape: tuple
    dtype: str
    live: tuple                       # (first_seg, last_seg) inclusive
    role: str = "act"                 # act | param | grad | state | staging | const
    space: str = "local"              # local | symm
    init: str = ""                    # "" | zeros | input:<tensor> | param:<tensor>
    layout: str = ""                  # for init: the layout to slice the global tensor with
    tensor: str = ""                  # the IR tensor this buffer holds (if any)
    alias: tuple = ()                 # (parent buffer id, "rank_block", rows): a view of the parent's own block

    @property
    def nbytes(self):
        n = 1
        for s in self.shape:
            n *= s
        return n * {"bf16": 2, "fp16": 2, "fp32": 4, "int32": 4, "int64": 8}[self.dtype]


@dataclass
class Task:
    id: str
    kind: str                         # op | coll | memset | copy
    seg: int                          # segment whose work this is (consumer / op segment)
    issue_seg: int                    # where it is issued (prefetch / deferral move it)
    stream: str                       # sm | comm
    deps: list = field(default_factory=list)      # task ids this must wait for
    args: dict = field(default_factory=dict)
    calib_key: str = ""
    after: list = field(default_factory=list)     # task ids this must be *issued* after (no event): a stream
                                                  # front-end wait may only be enqueued once its releaser is launched


@dataclass
class Plan:
    graph_key: str
    world: int
    segments: list                    # [{"idx", "op", "phase"}]
    buffers: list                     # [Buffer]
    tasks: list                       # [Task]
    checks: list = field(default_factory=list)    # [{"buffer", "tensor", "layout"}]
    pred_us: float = 0.0
    pred_peak_bytes: float = 0.0
    meta: dict = field(default_factory=dict)

    def buffer(self, bid):
        return next(b for b in self.buffers if b.id == bid)

    @property
    def plan_id(self):
        body = json.dumps([asdict(b) for b in self.buffers] + [asdict(t) for t in self.tasks], sort_keys=True, default=str)
        return hashlib.sha1(body.encode()).hexdigest()[:12]

    def to_json(self):
        return dict(graph_key=self.graph_key, world=self.world, segments=self.segments,
                    buffers=[asdict(b) for b in self.buffers], tasks=[asdict(t) for t in self.tasks],
                    checks=self.checks, pred_us=self.pred_us, pred_peak_bytes=self.pred_peak_bytes, meta=self.meta)

    @classmethod
    def from_json(cls, d):
        bufs = [Buffer(**{**b, "shape": tuple(b["shape"]), "live": tuple(b["live"]), "alias": tuple(b.get("alias", ()))}) for b in d["buffers"]]
        tasks = [Task(**t) for t in d["tasks"]]
        return cls(d["graph_key"], d["world"], d["segments"], bufs, tasks, d.get("checks", []), d.get("pred_us", 0.0),
                   d.get("pred_peak_bytes", 0.0), d.get("meta", {}))
