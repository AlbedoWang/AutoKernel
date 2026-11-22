"""The event graph build_program derives for a chain of tile programs, executed
task by task in random legal orders by a numpy task-level simulator (each task's units through kernel/tsim.py, a split
body's tile written when its last part runs; intermediates start as NaN), equals sequential execution -- two chained
GEMMs, norm -> GEMM -> activation, and a decode-like chain (q projection -> split-KV attention -> o projection).
Sharing one event between tasks with equal dependency sets keeps the dependency relation."""
import math
import random

import numpy as np

from autokernel.kernel.expr import Const, Tensor, Unary, exp, inv, rmax, rsqrt, rsum
from autokernel.kernel.kir import BoundaryTensor, KernelGraph, cta_tiling, derive, gpu_tiling
from autokernel.kernel.lower_plan import lower_plan
from autokernel.kernel.tsim import _Run
from autokernel.search.program import Body, build_program, chain_edges, producers_of


def _kg(name, sizes, order, ins, outs):
    return KernelGraph(name, dict(sizes), list(order), {n: BoundaryTensor(n, a) for n, a in ins.items()}, outs)


def _body(name, kg, grid, serial=()):
    plan = derive(kg, gpu_tiling(kg.key, grid=grid, serial=serial), cta_tiling(kg.key, consumer_wgs=1))
    P = lower_plan(plan)
    return Body(name, P, tuple(kg.inputs), tuple(list(kg.outputs) + list(kg.stats)))


def two_gemms(M=64, K=32, N=48, N2=40):
    X, W1 = Tensor("X", ("m", "k")), Tensor("W1", ("k", "n"))
    b1 = _body("g1", _kg("g1", {"m": M, "k": K, "n": N}, ["m", "k", "n"], {"X": ("m", "k"), "W1": ("k", "n")}, {"Y1": rsum("k", X * W1)}),
               (("m", 32), ("n", 16)), (("k", 16),))      # (persistent members share one CTA size: 128 threads)
    Y1, W2 = Tensor("Y1", ("m", "n")), Tensor("W2", ("n", "p"))
    b2 = _body("g2", _kg("g2", {"m": M, "n": N, "p": N2}, ["m", "n", "p"], {"Y1": ("m", "n"), "W2": ("n", "p")}, {"Y2": rsum("n", Y1 * W2)}),
               (("m", 32), ("p", 8)), (("n", 16),))
    return [b1, b2]


def norm_gemm_act(M=32, E=64, N=48):
    X, Gm = Tensor("X", ("m", "e")), Tensor("G", ("e",))
    b1 = _body("norm", _kg("norm", {"m": M, "e": E}, ["m", "e"], {"X": ("m", "e"), "G": ("e",)},
                           {"Xn": X * rsqrt(rsum("e", X * X) * Const(1.0 / E) + Const(1e-6)) * Gm}), (("m", 8),))
    Xn, W = Tensor("Xn", ("m", "e")), Tensor("W", ("e", "n"))
    b2 = _body("gemm", _kg("gemm", {"m": M, "e": E, "n": N}, ["m", "e", "n"], {"Xn": ("m", "e"), "W": ("e", "n")}, {"H": rsum("e", Xn * W)}),
               (("m", 32), ("n", 16)), (("e", 16),))
    Hh = Tensor("H", ("m", "n"))
    b3 = _body("act", _kg("act", {"m": M, "n": N}, ["m", "n"], {"H": ("m", "n")}, {"A": Unary("silu", Hh)}), (("m", 8), ("n", 16)))
    return [b1, b2, b3]


def decode_chain(g=2, s=4, d=16, k=256, e=32):
    X, Wq = Tensor("X", ("e",)), Tensor("Wq", ("e", "g", "s", "d"))
    b1 = _body("qproj", _kg("qproj", {"e": e, "g": g, "s": s, "d": d}, ["e", "g", "s", "d"], {"X": ("e",), "Wq": ("e", "g", "s", "d")},
                            {"Q": rsum("e", X * Wq)}), (("g", 1),))
    q, K, V = Tensor("Q", ("g", "s", "d")), Tensor("K", ("g", "k", "d")), Tensor("V", ("g", "k", "d"))
    sc = rsum("d", q * K) * Const(1.0 / math.sqrt(d))
    p = exp(sc - rmax("k", sc))
    b2 = _body("attn", _kg("attn", {"g": g, "s": s, "d": d, "k": k}, ["g", "s", "d", "k"], {"Q": ("g", "s", "d"), "K": ("g", "k", "d"), "V": ("g", "k", "d")},
                           {"O": rsum("k", p * V) * inv(rsum("k", p))}), (("g", 1), ("k", 64)), (("k", 16),))
    O, Wo = Tensor("O", ("g", "s", "d")), Tensor("Wo", ("g", "s", "d", "n"))
    b3 = _body("oproj", _kg("oproj", {"g": g, "s": s, "d": d, "n": e}, ["g", "s", "d", "n"], {"O": ("g", "s", "d"), "Wo": ("g", "s", "d", "n")},
                            {"Y": rsum("g", rsum("s", rsum("d", O * Wo)))}), (("n", 8),))
    return [b1, b2, b3]


def _inputs(bodies, rng):
    produced = {t for b in bodies for t in b.outputs}
    env = {}
    for b in bodies:
        for t, bt in b.P.kg.inputs.items():
            if t not in produced and t not in env:
                env[t] = rng.standard_normal([b.P.kg.axes[a] for a in bt.axes])
    return env


def _out_axes(b, t):
    for st in b.P.all_stmts():
        if st.op == "STORE" and st.attr["tensor"] == t:
            return st.attr["axes"]
    raise KeyError(t)


class TaskSim:
    """runs tasks unit by unit; buffers shared between bodies (producer layout = consumer layout in these chains)"""

    def __init__(self, bodies, env):
        self.bodies = bodies
        self.buf = dict(env)
        for b in bodies:
            for t in b.outputs:
                self.buf.setdefault(t, np.full([b.P.kg.axes[a] for a in _out_axes(b, t)], np.nan))
        self.parts_done = {}

    def run_unit(self, bi, u):
        b = self.bodies[bi]
        P = b.P
        if P.split:
            tile = u % b.n_tiles
            self.parts_done[(bi, tile)] = self.parts_done.get((bi, tile), 0) + 1
            if self.parts_done[(bi, tile)] < P.split[1]:
                return                                  # partial state only; the last part merges and writes
        r = _Run(P, {t: self.buf[t] for t in P.kg.inputs}, np.float64)
        r.outs = {t: self.buf[t] for t in b.outputs}
        tr = b.tile_ranges(u)
        off = {a: lo for a, (lo, hi) in tr.items()}
        ext = {a: hi - lo for a, (lo, hi) in tr.items()}
        for a in P.kg.order:
            off.setdefault(a, 0)
            ext.setdefault(a, P.ext[a])
        r.tile(off, ext)

    def run_program(self, prog, rng):
        cnt = [0] * prog.n_events
        left = list(range(len(prog.tasks)))
        while left:
            ready = [i for i in left if all(cnt[e] >= n for e, n in prog.tasks[i].wait)]
            assert ready, "deadlock: no task is ready"
            i = rng.choice(ready)
            left.remove(i)
            t = prog.tasks[i]
            for u in range(t.u0, t.u1):
                self.run_unit(t.body, u)
            for e in t.signal:
                cnt[e] += 1

    def run_sequential(self):
        for bi, b in enumerate(self.bodies):
            for u in range(b.units):
                self.run_unit(bi, u)


def _check(bodies, nprog, seeds=4):
    edges = chain_edges(bodies)
    prog, _ = build_program(bodies, edges, nprog)
    env = _inputs(bodies, np.random.default_rng(0))
    seq = TaskSim(bodies, env)
    seq.run_sequential()
    assert all(np.isfinite(seq.buf[t]).all() for b in bodies for t in b.outputs)
    for s in range(seeds):
        sim = TaskSim(bodies, env)
        sim.run_program(prog, random.Random(s))
        for b in bodies:
            for t in b.outputs:
                assert np.array_equal(sim.buf[t], seq.buf[t]), (t, s)
    return prog, edges


def test_two_gemms():
    prog, _ = _check(two_gemms(), nprog=6)
    assert prog.n_events > 0 and any(t.wait for t in prog.tasks)


def test_norm_gemm_act():
    _check(norm_gemm_act(), nprog=5)


def test_decode_chain_with_split():
    bodies = decode_chain()
    assert bodies[1].P.split is not None
    _check(bodies, nprog=8)


def test_static_lists_cover_every_task_once():
    bodies = norm_gemm_act()
    prog, _ = build_program(bodies, chain_edges(bodies), 4)
    flat = sorted(i for lst in prog.lists for i in lst)
    assert flat == list(range(len(prog.tasks)))
    # every list respects the producer order of its own tasks (a CTA never waits on a task later in its own list)
    pos = {i: (c, k) for c, lst in enumerate(prog.lists) for k, i in enumerate(lst)}
    for i, ps in enumerate(producers_of(prog.tasks, prog.need)):
        for p_ in ps:
            if pos[p_][0] == pos[i][0]:
                assert pos[p_][1] < pos[i][1]


def test_shared_events_keep_dependencies():
    """one event per distinct dependency set gives the same producer sets as one event per (task, edge)"""
    bodies = two_gemms()
    edges = chain_edges(bodies)
    prog, _ = build_program(bodies, edges, 6)
    shared = producers_of(prog.tasks, prog.need)
    # unfused: recompute directly
    from autokernel.search.program import _boxes, _intersect
    direct = [set() for _ in prog.tasks]
    for A, B, t in edges:
        axes = bodies[A].axes_of(t)
        sizes = {a: bodies[A].sizes[a] for a in axes}
        for ib, tb in enumerate(prog.tasks):
            if tb.body != B:
                continue
            inb = _boxes(bodies[B], range(tb.u0, tb.u1), axes, sizes)
            for ia, ta in enumerate(prog.tasks):
                if ta.body == A and any(_intersect(x, y) for x in _boxes(bodies[A], range(ta.u0, ta.u1), axes, sizes) for y in inb):
                    direct[ib].add(ia)
    assert [set(s) for s in shared] == direct
