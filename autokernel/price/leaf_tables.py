"""Library kernel timings indexed by shape, layout, dtype and operand residency."""
import json
import math
import os
from bisect import bisect_left
from itertools import product

from autokernel import paths


class LeafTable:
    def __init__(self, path=None, machine=None):
        path = path or paths.table("h100", "leaf_tables")
        self.gemm_rows = {}
        self.norm_tab = {}
        self.m = machine
        if os.path.exists(path):
            for line in open(path):
                if not line.startswith("{"):
                    continue
                r = json.loads(line)
                if r.get("probe") == "gemm" and "graph_ms" in r:
                    group = (r.get("b_layout"), r.get("weight_residency", "rotation"), r.get("dtype", "bf16"))
                    self.gemm_rows.setdefault(group, {})[r["M"], r["N"], r["K"]] = r["graph_ms"] * 1e-3
                elif r.get("probe") == "rmsnorm" and "graph_ms" in r:
                    self.norm_tab.setdefault(r["H"], []).append((r["M"], r["graph_ms"] * 1e-3))
        # Legacy measurements have no layout or residency metadata. Preserve their original row-count
        # support and nearest-(N,K) estimate when a qualified grid does not apply.
        self._legacy_index = {}
        for (m, n, k), price in self.gemm_rows.get((None, "rotation", "bf16"), {}).items():
            self._legacy_index.setdefault((n, k), []).append((m, price))
        for v in list(self._legacy_index.values()) + list(self.norm_tab.values()):
            v.sort()
        self._grids = {}
        for group, rows in self.gemm_rows.items():
            if group[0] is not None:
                axes = tuple(sorted({shape[i] for shape in rows}) for i in range(3))
                floor = {}
                for (m, _, _), price in rows.items():
                    floor[m] = min(price, floor.get(m, price))
                self._grids[group] = (axes, floor)
        self._estimates = {}

    @staticmethod
    def _interp(tab, x):
        if x <= tab[0][0]:
            return tab[0][1]
        for (x0, y0), (x1, y1) in zip(tab, tab[1:]):
            if x <= x1:
                a = (math.log(x) - math.log(x0)) / (math.log(x1) - math.log(x0))
                return math.exp(math.log(y0) + a * (math.log(y1) - math.log(y0)))
        (x0, y0), (x1, y1) = tab[-2], tab[-1]
        return y1 * x / x1

    @staticmethod
    def _bracket(axis, size):
        j = bisect_left(axis, size)
        if j == len(axis):
            return ((axis[-1], 1.0),)
        if j == 0 or axis[j] == size:
            return ((axis[j], 1.0),)
        lo, hi = axis[j - 1], axis[j]
        frac = math.log(size / lo) / math.log(hi / lo)
        return ((lo, 1.0 - frac), (hi, frac))

    def _grid_gemm(self, shape, group):
        """Interpolate a layout-qualified grid over its measured row-count domain."""
        grid = self._grids.get(group)
        if grid is None:
            return None
        axes, floors = grid
        if not axes[0][0] <= shape[0] <= axes[0][-1]:
            return None
        tab = self.gemm_rows[group]
        if shape in tab:
            return tab[shape]
        # Warm pricing requires support in the measured operating range.
        if group[1] == "warm" and any(not a[0] <= x <= a[-1] for a, x in zip(axes, shape, strict=True)):
            return None
        cache_key = group, shape
        if cache_key in self._estimates:
            return self._estimates[cache_key]
        anchor = tuple(min(max(x, a[0]), a[-1]) for a, x in zip(axes, shape, strict=True))
        brackets = [self._bracket(a, x) for a, x in zip(axes, anchor, strict=True)]
        rows = [(tuple(x for x, _ in corner), math.prod(w for _, w in corner)) for corner in product(*brackets)]
        if all(point in tab for point, _ in rows):
            price = math.exp(sum(weight * math.log(tab[point]) for point, weight in rows))
        else:
            if group[1] == "warm":
                return None
            # A partial calibration still supplies a measured reference and an extrapolation floor.
            anchor = min(tab, key=lambda s: sum(math.log(x / y) ** 2 for x, y in zip(s, shape, strict=True)))
            price = tab[anchor]
        if shape != anchor:
            floor = math.exp(sum(w * math.log(floors[m]) for m, w in brackets[0]))
            hbm = self.m.memories["hbm"].peak if self.m else 4.1e12
            compute = self.m.gpu.compute["tc"] if self.m else 6.5e14

            def body(m, n, k):
                return max(2 * (m * k + n * k + m * n) / hbm, 2 * m * n * k / compute)

            price = max(floor, price + body(*shape) - body(*anchor))
        self._estimates[cache_key] = price
        return price

    def gemm(self, M, N, K, *, b_layout=None, residency="rotation", dtype="bf16"):
        if b_layout is not None:
            return self._grid_gemm((M, N, K), (b_layout, residency, dtype))
        if residency != "rotation":
            return None
        tab = self._legacy_index.get((N, K))
        if tab:
            return self._interp(tab, M)
        # nearest measured shape's efficiency at this M, scaled by FLOPs (bounded below by the weight read)
        best = None
        for (n, k), t in self._legacy_index.items():
            d = abs(math.log(n * k) - math.log(N * K))
            if best is None or d < best[0]:
                best = (d, n, k, t)
        if best is None:
            if self.m is None:
                return 2 * M * N * K / 6.5e14 + 5e-6
            return max(2 * M * N * K / self.m.gpu.compute["tc"],
                       2 * (K * N + M * K + M * N) / self.m.memories["hbm"].peak) + self.m.launch("graph")
        _, n, k, t = best
        ref = self._interp(t, M)
        hbm = self.m.memories["hbm"].peak if self.m else 4.1e12
        launch = self.m.launch("graph") if self.m else 3e-6
        return max(ref * (N * K) / (n * k), (K * N + M * K + M * N) * 2 / hbm + launch)


_STREAM = {}


def stream_bw(m, traffic):
    """bytes / s a library streaming kernel reaches moving `traffic` bytes (read + write) through HBM: the contiguous
    torch copy_ table of the machine (autokernel/probes/libtables.py, cold L2: a copy of n bytes moves 2n), its own
    graph node removed, interpolated log-log over the traffic; the largest measurement's rate beyond it"""
    host = m.name.split("x")[0]
    if host not in _STREAM:
        rows = [json.loads(line) for line in open(paths.table(host, "copy")) if line.startswith("{")]
        launch = m.launch("graph")
        pts = sorted((2 * r["bytes"], 2 * r["bytes"] / max(r["cold_us"] * 1e-6 - launch, 2 * r["bytes"] / m.memories["hbm"].peak))
                     for r in rows if r.get("kind") == "contiguous")
        _STREAM[host] = pts
    pts = _STREAM[host]
    if traffic <= pts[0][0]:
        return pts[0][1]
    for (x0, y0), (x1, y1) in zip(pts, pts[1:]):
        if traffic <= x1:
            a = math.log(traffic / x0) / math.log(x1 / x0)
            return math.exp(math.log(y0) + a * (math.log(y1) - math.log(y0)))
    return pts[-1][1]


def stream_time(m, traffic):
    """seconds of the streaming body of a library kernel moving `traffic` bytes (stream_bw; no launch)"""
    return traffic / stream_bw(m, traffic) if traffic > 0 else 0.0


_ATTN_DECODE = {}


def attention_decode_time(m, impl, batch, q_heads, kv_heads, dim, keys, lse=True):
    """seconds of one library decode-attention call (one query per request over a KV cache of `keys` positions per
    request, cold L2) from the machine's table (autokernel/probes/attention_tables.py): exact in the heads and the head
    dim, interpolated log-log over the batch and the keys inside the measured grid; None outside it"""
    host = m.name.split("x")[0]
    if host not in _ATTN_DECODE:
        tab = {}
        path = paths.table(host, "attention_decode")
        if os.path.exists(path):
            for line in open(path):
                if line.startswith("{"):
                    r = json.loads(line)
                    if r.get("probe") == "attention_decode":
                        key = (r["impl"], r["Hq"], r["Hk"], r["D"], bool(r["lse"]))
                        tab.setdefault(key, {})[r["B"], r["keys"]] = r["cold_us"] * 1e-6
        _ATTN_DECODE[host] = tab
    rows = _ATTN_DECODE[host].get((impl, q_heads, kv_heads, dim, bool(lse)))
    if not rows:
        return None
    bs, ks = sorted({b for b, _ in rows}), sorted({k for _, k in rows})
    if not (bs[0] <= batch <= bs[-1] and ks[0] <= keys <= ks[-1]):
        return None
    corners = [(b, k, w1 * w2) for b, w1 in LeafTable._bracket(bs, batch) for k, w2 in LeafTable._bracket(ks, keys)]
    if any((b, k) not in rows for b, k, _ in corners):
        return None
    return math.exp(sum(w * math.log(rows[b, k]) for b, k, w in corners))
