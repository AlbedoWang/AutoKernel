"""The printed merge of two partial states (codegen/fold.py), compiled as C
on the CPU, equals contract.fold_states on random states -- including fully masked rows (max = -inf, sums 0) -- for
the contracts of flash attention, norm -> GEMM and the gated MLP."""
import ctypes
import os
import shutil
import subprocess
import tempfile

import numpy as np
import pytest

from autokernel.codegen.fold import merge_c_function
from autokernel.kernel.contract import fold_states
from autokernel.kernel.kir import cta_tiling, derive, gpu_tiling
from autokernel.kernel.lower_ops import lower
from tests.helpers import kernel_graphs as G

CC = shutil.which("cc") or shutil.which("gcc") or shutil.which("clang")


def _contract(g, grid, serial):
    kg = lower(g, [o.name for o in g.ops], G.no_tiling(g))
    plan = derive(kg, gpu_tiling(kg.key, grid=grid, serial=serial), cta_tiling(kg.key, consumer_wgs=1))
    return plan.stages[0].contract


def _compile(src):
    d = tempfile.mkdtemp()
    c = os.path.join(d, "m.c")
    so = os.path.join(d, "m.so")
    open(c, "w").write("#include <math.h>\n" + src + "\n")
    subprocess.check_call([CC, "-O1", "-shared", "-fPIC", "-o", so, c, "-lm"])
    return ctypes.CDLL(so)


def _states(contract, rows, inner, rng):
    """two raw states; a third of the rows empty (max -inf, sums 0) in either"""
    st = []
    for _ in range(2):
        empty = rng.random(rows) < 0.33
        s = {}
        for a in contract.accs:
            n_in = inner if (a.kind == "sum" and a.norm is not None and _is_wide(a)) else 1
            v = rng.standard_normal((rows, n_in)) * (5.0 if a.kind == "max" else 1.0)
            if a.kind == "max":
                v[empty] = -np.inf
            elif a.norm is not None:
                v[empty] = 0.0
            s[a.name] = v
        st.append(s)
    return st


def _is_wide(acc):
    from autokernel.kernel.expr import axes_of
    return len(axes_of(acc.node)) > len(axes_of(acc.norm.node))


@pytest.mark.skipif(CC is None, reason="no C compiler")
@pytest.mark.parametrize("case", ["attention", "norm_gemm", "gated_mlp"])
def test_printed_merge_equals_fold_states(case):
    if case == "attention":
        c = _contract(G.attention_graph(s=16, k=64, h=1, d=8), (("s", 16), ("h", 1)), (("k", 16),))
    elif case == "norm_gemm":
        c = _contract(G.norm_gemm_graph(m=16, e=64, n=16), (("m", 16), ("n", 16)), (("e", 16),))
    else:
        c = _contract(G.gated_mlp_graph(m=16, e=64, f=16), (("m", 16), ("f", 16)), (("e", 16),))
    rows, inner = 37, 8
    rng = np.random.default_rng(0)
    for trial in range(5):
        L, R = _states(c, rows, inner, rng)
        spans = {a.name: (rows, L[a.name].shape[1]) for a in c.accs}
        lib = _compile(merge_c_function(c, spans, name="m"))
        argv = []
        Lc = {k: np.ascontiguousarray(v, dtype=np.float64).copy() for k, v in L.items()}
        Rc = {k: np.ascontiguousarray(v, dtype=np.float64) for k, v in R.items()}
        for a in c.accs:
            argv += [Lc[a.name].ctypes.data_as(ctypes.c_void_p), Rc[a.name].ctypes.data_as(ctypes.c_void_p)]
        lib.m(*argv)
        ref = fold_states(c, [L, R])
        for a in c.accs:
            got, exp = Lc[a.name], np.broadcast_to(ref[a.name], Lc[a.name].shape)
            same = np.isclose(got, exp, rtol=1e-14, atol=0) | (np.isneginf(got) & np.isneginf(exp))
            assert same.all(), (case, a.name, trial)
