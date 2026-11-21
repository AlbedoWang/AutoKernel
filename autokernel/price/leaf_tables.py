"""Measured leaf tables: library kernels timed on the target machine.
gemm(M, N, K): cuBLAS bf16 time, log-log interpolated in M for a measured (N, K); otherwise a roofline
from the nearest measured efficiency."""
import json
import math
import os

from autokernel import paths


class LeafTable:
    def __init__(self, path=None, machine=None):
        path = path or paths.table("h200", "leaf_tables")
        self.gemm_tab = {}
        self.norm_tab = {}
        self.m = machine
        if os.path.exists(path):
            for line in open(path):
                if not line.startswith("{"):
                    continue
                r = json.loads(line)
                if r.get("probe") == "gemm" and "graph_ms" in r:
                    self.gemm_tab.setdefault((r["N"], r["K"]), []).append((r["M"], r["graph_ms"] * 1e-3))
                elif r.get("probe") == "rmsnorm" and "graph_ms" in r:
                    self.norm_tab.setdefault(r["H"], []).append((r["M"], r["graph_ms"] * 1e-3))
        for v in list(self.gemm_tab.values()) + list(self.norm_tab.values()):
            v.sort()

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

    def gemm(self, M, N, K):
        tab = self.gemm_tab.get((N, K))
        if tab:
            return self._interp(tab, M)
        # nearest measured shape's efficiency at this M, scaled by FLOPs (bounded below by the weight read)
        best = None
        for (n, k), t in self.gemm_tab.items():
            d = abs(math.log(n * k) - math.log(N * K))
            if best is None or d < best[0]:
                best = (d, n, k, t)
        if best is None:
            return 2 * M * N * K / 6.5e14 + 5e-6
        _, n, k, t = best
        ref = self._interp(t, M)
        hbm = self.m.memories["hbm"].peak if self.m else 4.1e12
        return max(ref * (N * K) / (n * k), (K * N + M * K + M * N) * 2 / hbm + 3e-6)
