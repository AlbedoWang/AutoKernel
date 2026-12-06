"""Subgraph clustering (search/repeated.py, search/cluster.py) on whole models traced from their upstream code at small
sizes (workloads/registry.py): the HF Llama decode step, the Wan denoising step, the TorchTitan Llama training step.
CPU, no solver; the problems of T2 / T3 are priced (AK_PRICE_WORKERS on a many-core host).
  T1  the clustering is a function of the graph's structure: renaming every op, tensor and axis changes nothing
  T2  the clustered problem is the same at two depths, up to the representative's weight
  T3  options across blocks stay: fusion edges from a block's last ops to the next block's first ops, and the windows
      they propose in every pair of neighbouring blocks
  T4  the blocks expand to the graph: each generic block is the representative's ops renamed (the same kinds, specs,
      dtypes, sizes and edges), and every op is in one block or outside the runs
usage: AK_PRICE_WORKERS=32 python -m pytest tests/unit/test_cluster.py"""
import random
from collections import Counter

import pytest

pytestmark = pytest.mark.slow

LLAMA = dict(vocab_size=256, hidden_size=128, intermediate_size=256, num_attention_heads=16, num_key_value_heads=8,
             max_position_embeddings=64)
WAN = dict(num_attention_heads=4, attention_head_dim=32, text_dim=64, freq_dim=32, ffn_dim=256, latent=(16, 3, 8, 8),
           text_len=16)


def decode(layers):
    return dict(kind="torch", model="llama_decode", L=layers, batch=2, mesh=[8], config=LLAMA,
                ends=dict(head=True, tail=True))


def wan(layers):
    return dict(kind="torch", model="wan_t2v", L=layers, batch=1, mesh=[8], config=WAN, ends=dict(head=True, tail=True))


def train(layers):
    # (TorchTitan's debugmodel flavor has 6 layers: the 8B flavor's first `layers`, over a short document)
    return dict(kind="torch", model="llama_train", flavor="8B", L=layers, seq=64, mesh=[8])


def structure_of(d):
    from autokernel.search.problem import structure
    from autokernel.workloads.registry import workload
    g, kw = workload(d)
    return structure(g, **kw), g, kw


def problem_of(d):
    from autokernel.price import machine as PM
    from autokernel.search.problem import build
    from autokernel.workloads.registry import workload
    g, kw = workload(d)
    m, tab = PM.load("h100x8")
    return build(g, m, tab, **kw)


def layout(s):
    """the clustering of a structure by positions in its order: per op, its role's position and instance; the runs"""
    pos = {n: i for i, n in enumerate(s.seq)}
    roles = [(pos[s.clusters.roles[n][0]], s.clusters.roles[n][1]) for n in s.seq]
    runs = [(run.parts, run.count, run.owners, run.rep, run.reach) for run in s.fold.runs]
    return roles, runs, sorted(s.fold.carriers)


@pytest.fixture(scope="module")
def decode8():
    return structure_of(decode(8))


def test_renaming_every_name_changes_no_clustering(decode8):
    """T1: the traced graph with every op, tensor and axis renamed at random clusters into the same roles, runs,
    owners, representative and carriers (by position in the order)"""
    from autokernel.mesh.serialize import graph_from_json, graph_to_json
    from autokernel.search.export import rename_tensors
    from autokernel.search.problem import structure
    from autokernel.workloads.registry import workload

    g, kw = workload(decode(8))
    data = graph_to_json(g)
    # (a name equal to a key of the serialized graph itself -- an axis "k" or "b", an expression node's fields --
    # stays: renaming it would rewrite the serialization's own fields)
    keys = set()

    def collect(x):
        if isinstance(x, dict):
            keys.update(x)
            for v in x.values():
                collect(v)
        elif isinstance(x, (list, tuple)):
            for v in x:
                collect(v)
    collect(data)
    names = [n for n in [o.name for o in g.ops] + list(g.tensors) + list(g.axes) if n not in keys]
    rng = random.Random(0)
    fresh = rng.sample(range(10 ** 6, 10 ** 7), len(names))
    ren = {n: f"q{k}" for n, k in zip(names, fresh)}
    assert len(ren) > 0.9 * (len(g.ops) + len(g.tensors) + len(g.axes))
    renamed = graph_from_json(g, rename_tensors(data, ren))
    kw = {k: {ren.get(t, t): rename_tensors(lay, ren) for t, lay in v.items()} for k, v in kw.items()}
    s1, _, _ = decode8
    s2 = structure(renamed, **kw)
    assert s1.fold is not None and s2.fold is not None
    assert layout(s1) == layout(s2)


@pytest.mark.parametrize("model, depths", [(decode, (8, 16)), (wan, (8, 12)), (train, (20, 24))])
def test_the_clustered_problem_does_not_grow_with_depth(model, depths):
    """T2: at two depths the clustered problem has the same owners and carriers, the same candidates, transfers and
    needs (their providers, sizes and prices), the representative priced for every generic block, and every object of
    a generic block equivalent to one of the representative (search/cluster.Twins).  (The depths leave
    more than twice the reach of generic blocks: carriers lie within the reach of an owned block; the training step's
    reach is 4, from its gathers hoisted one segment apart)"""
    def summary(p):
        from autokernel.search.cluster import Twins
        Twins(p)                # (every object of a generic block has its equivalent in the representative)
        run, = p.fold.runs
        cands = Counter((getattr(c, "provider", "lib"), len(getattr(c, "window", (c.op,))), round(c.time, 15),
                         round(c.link, 15)) for c in p.cands)
        xfers = Counter((x.real.kind, x.real.depth, x.real.chunks, round(x.time, 15)) for x in p.xfers)
        needs = Counter((ph, d.get("mode")) for (_, ph, _), d in p.needs.items())
        return (len(run.owners), run.rep, run.reach, len(p.fold.carriers), cands, xfers, needs), run
    (a, run_a), (b, run_b) = (summary(problem_of(model(n))) for n in depths)
    assert a == b
    assert run_b.count - run_a.count == depths[1] - depths[0]
    assert run_b.stands_for - run_a.stands_for == depths[1] - depths[0] and run_a.stands_for > 0


def test_options_across_blocks_stay(decode8):
    """T3: the clustered problem has fusion edges from the representative's last ops to the next block's first ops and
    from the block before it into the representative; windows proposed from them occur in every pair of neighbouring
    blocks of the run"""
    from autokernel.search import fusion
    p = problem_of(decode(8))
    run, = p.fold.runs
    block = {n: run.block(p.pos[n]) for n in p.seq}
    cross = [e for e in p.fusion.edges if e.kind == "flow" and block[e.producer] is not None
             and block[e.consumer] is not None and block[e.consumer] == block[e.producer] + 1]
    assert any(block[e.producer] == run.rep for e in cross)
    assert any(block[e.consumer] == run.rep for e in cross)
    proposed = fusion.propose(p.fusion, p, {e: 1.0 for e in cross})
    across = Counter()
    for w in proposed:
        blocks = {block[n] for n in w}
        if None not in blocks and len(blocks) == 2:
            across[min(blocks)] += 1
    assert set(across) == set(range(run.count - 1))
    generic = [b for b in range(run.count - 1) if b not in run.owners and b + 1 not in run.owners]
    assert generic and {across[b] for b in generic} == {across[run.rep]}


def test_the_blocks_expand_to_the_graph(decode8):
    """T4: every generic block binds to the representative op by op -- the same kind, spec (renamed), port dtypes and
    sizes, and every edge between two ops of the block is the renamed edge -- and the blocks and the ops outside the
    runs hold every op of the graph once"""
    s, _, _ = decode8
    g, clusters, run = s.g, s.clusters, s.fold.runs[0]
    rep = [s.seq[i] for i in run.segments(run.rep)]
    seen = Counter()
    for i in range(run.count):
        ops = [s.seq[j] for j in run.segments(i)]
        seen.update(ops)
        names = clusters.binding(tuple(rep), tuple(ops))
        assert names is not None, i
        for a, b in zip(rep, ops):
            oa, ob = g.op_by_name(a), g.op_by_name(b)
            assert (oa.kind, oa.phase, len(oa.inputs), len(oa.outputs)) == (ob.kind, ob.phase, len(ob.inputs),
                                                                          len(ob.outputs))
            assert [names.get(t, t) for t in oa.inputs] == list(ob.inputs)
            assert [names.get(t, t) for t in oa.outputs] == list(ob.outputs)
            for t, u in zip((*oa.inputs, *oa.outputs), (*ob.inputs, *ob.outputs)):
                ta, tb = g.tensors[t], g.tensors[u]
                assert ta.dtype == tb.dtype
                assert [g.axes[x].size for x in ta.axes] == [g.axes[x].size for x in tb.axes]
    seen.update(n for i, n in enumerate(s.seq) if run.block(i) is None)
    assert seen == Counter(s.seq)


def test_wan_rotary_rewrite_is_the_upstream_function():
    """the Wan workload's own rotary pieces (workloads/wan_torch.half_rope) compute diffusers' WanTransformer3DModel
    exactly: the same outputs, bit for bit, in fp32 and bf16, from the same weights and inputs"""
    import copy

    import torch
    from diffusers import WanTransformer3DModel

    from autokernel.workloads import wan_torch
    cfg = {**wan_torch.CONFIG, **WAN}
    torch.manual_seed(0)
    base = WanTransformer3DModel(**dict({k: v for k, v in cfg.items() if k not in ("latent", "text_len")},
                                        num_layers=3)).float().eval()
    args = wan_torch._inputs(cfg, 1)
    for dtype in (torch.float32, torch.bfloat16):
        upstream = copy.deepcopy(base).to(dtype)
        ours = wan_torch.half_rope(copy.deepcopy(base).to(dtype))
        a = tuple(x.to(dtype) if x.is_floating_point() else x for x in args)
        with torch.no_grad():
            assert torch.equal(upstream(*a, return_dict=False)[0], ours(*a, return_dict=False)[0]), dtype
