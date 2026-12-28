"""H100 search with contiguous local ranks and an offline AutoParallel RoCE proxy.

The parameters and log2 interpolation follow meta-pytorch/autoparallel
099ba293586192f7978cc419902d26e492d1bb53, cost_models/nccl_cost_model.py
(_profile_collective_time). The profile and its license are in _autoparallel/.
"""
import math
from collections import Counter

from autokernel.mesh.ir import Illegal
from autokernel.price.transfer import NCCL_OF, mover_time
from proto.ir_study.common._autoparallel import h100_nvswitch_roce_400g as profile
from proto.ir_study.common.cases import WORLD


def remote(members):
    return min(members) // WORLD != max(members) // WORLD


def collective_time(m, kind, size, members):
    """Seconds for one actual collective, excluding local packs. AG uses output bytes, RS input bytes."""
    n = len(members)
    if kind == "rotation":
        kind, size = "all_to_all", size * n / (n - 1)
    if size <= 0:
        return 0.
    if not remote(members):
        return mover_time(m, NCCL_OF[kind], size, n)
    counts = Counter(r // WORLD for r in members)
    key = len(counts), max(counts.values())
    table = profile.H100_NVSWITCH_ROCE_400G_RUNTIME_TABLES[kind]
    if len(set(counts.values())) != 1 or key not in table:
        raise Illegal(f"{kind}: no RoCE profile for ranks {members}")
    latency, peak = table[key]
    ramp = profile.H100_NVSWITCH_ROCE_400G_RUNTIME_RAMPS[kind][key]
    x = min(math.log2(max(1, int(size // n) >> 6)), len(ramp) - 1)
    lo = int(x)
    correction = ramp[lo] * (1 - (x - lo)) + ramp[math.ceil(x)] * (x - lo)
    return (latency + size / (1000 * peak * correction)) * 1e-6
