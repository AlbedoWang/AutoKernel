"""Chunked gathers / pushes are offered only with chunk counts that divide the sharded block's rows (the lowering chunks
along the leading axis: runtime/lower.py fused_stream / fused_push).  A Llama layer with batch 8 on 8 GPUs has one batch
row per GPU when sharded by batch: suite_mc_r/l8b_T8192 chose a 2-chunk stream of X2n_0 from u:S(b) and failed to lower."""
import os

import pytest

os.environ.setdefault("AK_MACHINE", "h100x8")

pytest.importorskip("gurobipy")

from autokernel.mesh.ir import replicated, sharded  # noqa: E402
from autokernel.price import machine as PM  # noqa: E402
from autokernel.runtime.shapes import local_shape  # noqa: E402
from autokernel.search.caps import chunks_fit  # noqa: E402
from autokernel.search.problem import LIB_REALIZATIONS, build  # noqa: E402
from autokernel.search.providers import GenProvider, any_skeleton_executable  # noqa: E402
from autokernel.search.space import FULL  # noqa: E402
from autokernel.workloads.registry import workload  # noqa: E402

SIZES = dict(B=8, S=64, e=256, h=4, d=64, f=512, kv=2)


def _layer(B):
    return workload(dict(kind="llama", L=1, sizes=dict(SIZES, B=B), fwd_only=True, world=8, mesh=[8]))


@pytest.fixture(scope="module")
def layer():
    return _layer(8)


def test_chunks_fit_counts_the_block_rows(layer):
    g, _ = layer
    t = "X2n_0"
    u = g.mesh.names[0]
    lead = g.tensors[t].axes[0]
    by_lead = sharded(g, t, u, lead)
    assert local_shape(g, t, by_lead)[0] == SIZES["B"] // 8 == 1
    assert chunks_fit(g, t, by_lead, 1) and not chunks_fit(g, t, by_lead, 2) and not chunks_fit(g, t, by_lead, 4)
    assert chunks_fit(g, t, replicated(g, t), 4)


def _chunk_violations(g, p):
    W = g.mesh.world
    bad, chunked = [], 0
    for c in p.cands:
        for t, md in c.modes.items():
            kind, _, k = md.partition(":")
            if not k.isdigit() or int(k) <= 1:
                continue
            chunked += 1
            if kind in ("slib", "stream") and t in c.ins:            # gathered into the consumer: W blocks of rows / W
                rows = local_shape(g, t, c.ins[t])[0] // W
            elif kind in ("plib", "push") and t in c.outs:           # pushed out of the producer: the sharded block
                rows = local_shape(g, t, c.outs[t])[0]
            else:
                continue
            if rows % int(k):
                bad.append((c.name, rows))
    return bad, chunked


@pytest.mark.parametrize("B", [8, 32])
@pytest.mark.parametrize("gen", [False, True])
def test_no_chunked_candidate_splits_a_block_unevenly(gen, B):
    """batch 8: every gathered / pushed activation is one batch row per GPU -- no chunked candidate at all (before the
    fix: slib:2 / slib:4 of Xn_0 and stream:2 of X2n_0 were offered); batch 32: four rows -- 2 and 4 chunks stay"""
    m, tab = PM.load("h100x8")
    g, kw = _layer(B)
    gp = GenProvider(m, executable=any_skeleton_executable, general=False) if gen else None
    p = build(g, m, tab, gen=gp, realizations=LIB_REALIZATIONS, space=FULL, **kw)
    bad, chunked = _chunk_violations(p.g, p)      # (the candidates' graph: extraction classes)
    assert not bad, bad[:5]
    if B == 32:
        assert chunked > 0, "chunked streams / pushes must stay where the rows divide"


@pytest.mark.parametrize("B", [256, 2048])
def test_staged_waits_cover_whole_m_tiles(B):
    """a streamed all-gather into a generated GEMM waits per 128-row M tile on its owner block's chunk flags: the block
    must be whole tiles per chunk (suite_mc_r l70b_decode_B256_N8192: 32 rows per owner block -> "staged A: 32 rows per
    owner block not a multiple of the M tile 128" at run time).  B 2048: 256 rows -> streams stay"""
    import math
    m, tab = PM.load("h100x8")
    g, kw = workload(dict(kind="llama_decode", L=1, sizes=dict(B=B, N=256, e=512, h=8, d=64, f=1024, kv=2), world=8, mesh=[8]))
    gp = GenProvider(m, executable=any_skeleton_executable, general=False)
    p = build(g, m, tab, gen=gp, realizations=LIB_REALIZATIONS, space=FULL, **kw)
    W = g.mesh.world
    bad, streamed = [], 0
    for c in p.cands:
        for t, md in c.modes.items():
            kind, _, k = md.partition(":")
            if kind != "stream" or t not in c.ins:
                continue
            streamed += 1
            rows = math.prod(local_shape(g, t, c.ins[t])[:-1]) // W
            if rows % (128 * int(k or 1)):
                bad.append((c.name, rows))
    assert not bad, bad[:5]
    if B == 2048:
        assert streamed > 0, "streams must stay where the owner blocks are whole tiles"
