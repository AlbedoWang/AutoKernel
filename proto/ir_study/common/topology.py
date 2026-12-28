"""Physical NCCL subgroup timings on two EFA hosts. Single-host prices stay unchanged."""
import json
from collections import Counter
from functools import lru_cache
from pathlib import Path

from autokernel.mesh.ir import Illegal
from autokernel.price.hw import _loglog
from autokernel.price.transfer import NCCL_OF, mover_time
from proto.ir_study.common.cases import WORLD

profile = Path(__file__).resolve().parents[3] / "autokernel/data/subgroups/efa.jsonl"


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
