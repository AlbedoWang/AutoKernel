"""Physical subgroup timings on two EFA hosts. Single-host prices stay unchanged."""
import json
from bisect import bisect_left
from collections import Counter
from functools import lru_cache
from math import gcd
from pathlib import Path

from autokernel import paths
from autokernel.mesh.ir import Illegal
from autokernel.price.hw import _loglog
from autokernel.price.transfer import NCCL_OF, mover_time

WORLD = 8  # ranks per H100 host
profile = Path(paths.DATA) / "subgroups" / "efa.jsonl"


def remote(members):
    return min(members) // WORLD != max(members) // WORLD


@lru_cache(None)
def _measured():
    tables = {}
    for line in profile.read_text().splitlines():
        row = json.loads(line)
        key = row["prim"], row["group"]
        tables.setdefault(key, []).append((row["bytes"], row["us"] * 1e-6))
    return {key: sorted(points) for key, points in tables.items()}


def p2p_time(signature, peak):
    """Exact measured send/receive path only, with staging already included."""
    table = _measured().get(("p2p", signature), ())
    return next((t for size,t in table if size == peak), None)


def collective_group(members):
    counts = Counter(r // WORLD for r in members)
    if len(set(counts.values())) == 1:
        group = f"{len(counts)}x{max(counts.values())}"
        if any(label == group for _, label in _measured()):
            return group
    return None


def collective_time(m, kind, size, members):
    """Use full local bytes for AR/A2A, AG output, RS input, actual sent bytes for a rotation."""
    if size <= 0:
        return 0.
    if not remote(members):
        n = len(members)
        if kind == "rotation":
            kind, size = "all_to_all", size * n / (n - 1)
        return mover_time(m, NCCL_OF[kind], size, n)
    key = kind, collective_group(members)
    table = _measured().get(key)
    if not table:
        raise Illegal(f"{kind}: no EFA profile for {members}")
    if size < table[0][0] or size > table[-1][0]:
        raise ValueError(("outside measured EFA range", key, size))
    return _loglog(table, size)


@lru_cache(None)
def _pair_grid(kind):
    tables = _measured()
    return sorted((n, backend, t) for backend in ("nccl", "nvshmem")
                  for n, t in tables.get((f"{backend}_{kind}", "2x1"), ()))


@lru_cache(None)
def pair_price(op, payload):
    """BF16 duplex transfers. Interpolate only between points won by the same backend."""
    kind = op.removeprefix("nccl:").replace("-", "_")
    if kind in ("p2p", "all_to_all"):
        kind = "rotation"
    size = payload * 2 if kind in ("all_gather", "reduce_scatter") else payload
    grid = _pair_grid(kind)
    j = bisect_left(grid, (size,))
    if j == len(grid):
        return None
    n, backend, seconds = grid[j]
    if n != size:
        if not j or grid[j-1][1] != backend:
            return None
        seconds = _loglog([(grid[j-1][0], grid[j-1][2]), (n, seconds)], size)
    # Matched graph replays measure the part of the shorter interval lost to contention.
    key = f"{backend}_{kind}"
    lost = _measured().get((key + "_lost", "2x1"), ())
    window = _measured().get((key + "_window", "2x1"), ())
    pressure = 0.
    if window and window[0][0] <= size <= window[-1][0]:
        pressure = min(1., max(0., sum(t for _, t in lost) / sum(t for _, t in window)))
    return backend, seconds, pressure


def pattern(edges, local_size):
    members = sorted({d for src, dst, _ in edges for d in (src, dst)})
    rank = {d: i for i, d in enumerate(members)}
    hosts = Counter(d // local_size for d in members)
    unit = gcd(*(size for _, _, size in edges))
    pairs = sorted(edges, key=lambda e: e[:2])
    group = "+".join(str(n) for n in hosts.values())
    signature = ",".join(f"{rank[s]}>{rank[d]}*{n // unit}" for s, d, n in pairs)
    sent, received = Counter(), Counter()
    for s, d, size in pairs:
        sent[s] += size
        received[d] += size
    peak = max(max(sent.values()), max(received.values()))
    return f"{group}/{signature}", peak, sent + received
