"""Machine model.  Every performance constant comes from a profile JSON in data/machines/ (measured by hardware
probes, or a seed assembled from earlier measurements); nothing here is hard-coded. One law covers every mover at every level (Little's law with a soft min):

    bw(inflight) = (peak^-p + (inflight / latency)^-p)^(-1/p)          knee = peak * latency

`inflight` is bytes in flight: CTAs x bytes per CTA iteration for SM movers, the transfer size for
an engine (CE / NCCL) whose per-op fixed cost dominates small transfers. A node is in the
THROUGHPUT regime when its in-flight bytes reach kappa * knee, else LATENCY."""
import hashlib
import json
import math
from dataclasses import asdict, dataclass, field

KAPPA = 0.8


@dataclass(frozen=True)
class BWCurve:
    peak: float                 # B/s
    latency: float              # s, round trip of one request at this level
    p: float = 3.0

    def bw(self, inflight=math.inf):
        if inflight <= 0:
            return 0.0
        if math.isinf(inflight):
            return self.peak
        lin = inflight / self.latency
        return (self.peak ** -self.p + lin ** -self.p) ** (-1.0 / self.p)

    @property
    def knee(self):
        """bandwidth-delay product: bytes in flight needed to reach ~peak"""
        return self.peak * self.latency

    def regime(self, inflight):
        return "TP" if inflight >= KAPPA * self.knee else "LAT"


@dataclass(frozen=True)
class Mover:
    """moves bytes between two memory spaces; t(n) = fixed + n / curve.bw(inflight), or a measured
    (bytes, seconds) table interpolated log-log when the engine's curve is not Little-shaped (NCCL)"""
    name: str
    executor: str               # ldst | tma | sm_copy | ce | nccl | nvls | rdma
    src: str                    # memory space: hbm | l2 | peer_hbm | host
    dst: str                    # sm (consumed in registers) | hbm | peer_hbm
    curve: BWCurve
    fixed: float = 0.0          # s per operation (CE issue, NCCL launch + protocol)
    occupies: str = "sm"        # contention class: sm | ce | none
    duplex: float = 1.0         # aggregate bidirectional / unidirectional throughput
    table: tuple = ()           # ((bytes, seconds), ...) sorted by bytes
    run: float = 0.0            # bytes: accesses in contiguous runs shorter than this cost run / bytes more (0: none)
    landing: tuple = ()         # ((bytes, fraction), ...): an L2 prefetch's share of the cold -> warm read gap

    def time(self, nbytes, inflight=math.inf, bidir=False):
        if nbytes <= 0:
            return 0.0
        if self.table:
            t = _loglog(self.table, nbytes)
        else:
            t = self.fixed + nbytes / self.curve.bw(min(inflight, nbytes))
        return t * (2.0 / self.duplex if bidir and self.duplex < 2.0 else 1.0)

    def regime(self, nbytes, inflight=math.inf):
        """TP when the per-op fixed cost is amortized and enough bytes are in flight"""
        if self.table:
            t = _loglog(self.table, nbytes)
            return "TP" if nbytes / t >= KAPPA * self.curve.peak else "LAT"
        return ("TP" if self.fixed * self.curve.peak <= (1 - KAPPA) / KAPPA * nbytes
                and self.curve.regime(min(inflight, nbytes)) == "TP" else "LAT")


def _loglog(tab, x):
    if x <= tab[0][0] or len(tab) == 1:
        return tab[0][1]                                    # below the smallest measured size: latency floor
    for (x0, y0), (x1, y1) in zip(tab, tab[1:]):
        if x <= x1:
            a = (math.log(x) - math.log(x0)) / (math.log(x1) - math.log(x0))
            return math.exp(math.log(y0) + a * (math.log(y1) - math.log(y0)))
    (x0, y0), (x1, y1) = tab[-2], tab[-1]
    return y1 + (x - x1) * (y1 - y0) / (x1 - x0)          # linear beyond the last point (bandwidth bound)


@dataclass(frozen=True)
class SyncPrim:
    kind: str                   # stream_event | flag_poll | barrier_kernel | cta_barrier | lamport | memop | nccl_implicit
    latency: float              # s, one-way (signal to observed) or full barrier for barrier_kernel
    needs_persistent: bool      # in-kernel waits: only safe on grids <= 1 wave (multi-wave pathology)
    capturable: bool = True


@dataclass(frozen=True)
class GPULevel:
    sms: int
    max_ctas_sm: int
    max_warps_sm: int
    smem_sm: int                # bytes
    regs_sm: int
    l2_bytes: int
    hbm_bytes: int
    l2_usable_frac: float       # the share of l2_bytes a re-read working set stays resident in (autokernel/probes/l2.py)
    compute: dict               # FLOP/s or op/s: tc (bf16 dense), ew (fp32 elementwise), sfu
    iter_latency: float         # s, serial loop-iteration floor inside a CTA
    launch: dict                # s: eager (per launch, host-bound), graph (per node), event_hop
    cta_rate: float = 1.5e9     # CTAs/s the block scheduler launches (empty-kernel grid sweep)

    def resident(self, warps, smem=0, regs_per_thread=0):
        """resident CTAs per SM for a kernel's resources"""
        n = min(self.max_ctas_sm, self.max_warps_sm // max(1, warps))
        if smem:
            n = min(n, self.smem_sm // smem)
        if regs_per_thread:
            n = min(n, self.regs_sm // (regs_per_thread * 32 * warps))
        return max(0, n)


@dataclass
class Machine:
    name: str
    world: int
    gpu: GPULevel
    memories: dict              # name -> BWCurve (hbm, l2, peer_hbm read by SMs)
    movers: dict                # name -> Mover
    syncs: dict                 # kind -> SyncPrim
    contention: dict = field(default_factory=dict)   # "victim|interferer" -> gamma (slowdown factor)
    cta_concurrency: dict = field(default_factory=dict)  # "w{warps}_e{elems/thread}_s{stages}" -> c in (0, 1]
    host: dict = field(default_factory=dict)             # runner kind -> task kind -> eager issue seconds
    source: dict = field(default_factory=dict)       # provenance per entry (profile run, seed, ...)
    profile_id: str = ""

    # ---- io ----------------------------------------------------------------------------------
    @classmethod
    def load(cls, name_or_path):
        from autokernel.paths import machine_json
        path = name_or_path if name_or_path.endswith(".json") else machine_json(name_or_path)
        with open(path) as f:
            raw = f.read()
        d = json.loads(raw)
        m = cls(
            name=d["name"], world=d["world"], gpu=GPULevel(**d["gpu"]),
            memories={k: BWCurve(**v) for k, v in d["memories"].items()},
            movers={k: Mover(name=k, curve=BWCurve(**v.pop("curve")),
                             table=tuple(tuple(x) for x in v.pop("table", ())),
                             landing=tuple(tuple(x) for x in v.pop("landing", ())), **v)
                    for k, v in d["movers"].items()},
            syncs={k: SyncPrim(kind=k, **v) for k, v in d["syncs"].items()},
            contention=d.get("contention", {}), cta_concurrency=d.get("cta_concurrency", {}), host=d.get("host", {}),
            source=d.get("source", {}))
        m.profile_id = hashlib.sha1(raw.encode()).hexdigest()[:12]
        return m

    def to_json(self):
        d = dict(name=self.name, world=self.world, gpu=asdict(self.gpu),
                 memories={k: asdict(v) for k, v in self.memories.items()},
                 movers={}, syncs={}, contention=self.contention, cta_concurrency=self.cta_concurrency, host=self.host,
                 source=self.source)
        for k, v in self.movers.items():
            e = asdict(v)
            e.pop("name")
            e["table"] = [list(x) for x in v.table]
            e["landing"] = [list(x) for x in v.landing]
            d["movers"][k] = e
        for k, v in self.syncs.items():
            e = asdict(v)
            e.pop("kind")
            d["syncs"][k] = e
        return json.dumps(d, indent=1)

    # ---- queries -----------------------------------------------------------------------------
    def gamma(self, victim, interferer):
        return self.contention.get(f"{victim}|{interferer}", 1.0)

    def launch(self, mode):
        return self.gpu.launch["graph" if mode == "graph" else "eager"]
