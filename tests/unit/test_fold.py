"""T9: the fold of the repeated structure (search/fold.py) on the traced HF Llama decode model at small sizes -- head,
the layers, tail -- through the stages search/problem.build runs before any price (search/problem.structure): e-graph
extraction, subgraph clustering, the convex fusion windows and their occurrence groups.  CPU, no solver.
usage: AK_PRICE_WORKERS=8 python -m pytest tests/unit/test_fold.py"""
import pytest

pytestmark = pytest.mark.slow

SMALL = dict(vocab_size=256, hidden_size=128, intermediate_size=256, num_attention_heads=16, num_key_value_heads=8,
             max_position_embeddings=64)


def parts(layers):
    from autokernel.search.problem import structure
    from autokernel.workloads.registry import workload

    g, kw = workload(dict(kind="torch", model="llama_decode", L=layers, batch=2, mesh=[8], config=SMALL,
                          ends=dict(head=True, tail=True)))
    return structure(g, **kw)


@pytest.fixture(scope="module")
def eight():
    return parts(8)


@pytest.fixture(scope="module")
def two():
    return parts(2)


def test_two_layers_do_not_fold(two):
    assert two.clusters is not None and two.fold is None


def test_the_layers_between_the_ends_fold_into_one_run(eight, two):
    """one run whose blocks are whole layers: six more layers are six more blocks of segments"""
    assert eight.fold is not None
    run, = eight.fold.runs
    assert 6 * run.period == len(eight.seq) - len(two.seq)
    assert run.count >= 6                                # (the first and the last layer may differ: head, tail)
    assert 0 <= run.start and run.start + run.count * run.period <= len(eight.seq)


def test_every_segment_is_priced_once(eight):
    """the representative's weight is the blocks it stands for; a block it stands for has weight 0"""
    fold, S = eight.fold, len(eight.seq)
    run, = fold.runs
    assert sum(fold.weight(s) for s in range(S)) == S
    for s in range(S):
        i = run.block(s)
        assert fold.weight(s) == (1 if i is None or i in (0, run.count - 1) else run.count - 2 if i == 1 else 0)
        assert fold.built(s) == (i is None or not 3 <= i <= run.count - 3)


def test_the_blocks_of_the_run_bind_position_by_position(eight):
    run, = eight.fold.runs
    blocks = [[eight.seq[s] for s in run.segments(i)] for i in range(run.count)]
    for block in blocks[1:]:
        names = eight.clusters.binding(blocks[0], block)
        assert names is not None and [names[n] for n in blocks[0]] == block


def test_a_window_over_the_representative_has_its_class_in_every_block_it_stands_for(eight):
    """every fusion window with an op in the representative block, moved by whole blocks onto each block the
    representative stands for, is a window of the same class: the columns over those blocks are the representative's"""
    run, = eight.fold.runs
    pos = {n: s for s, n in enumerate(eight.seq)}
    group_of = {w.ops: gid for gid, group in enumerate(eight.groups) for w, _ in group}
    over = [(ops, gid) for ops, gid in group_of.items() if any(run.block(pos[n]) == 1 for n in ops)]
    assert over
    for ops, gid in over:
        for i in range(2, run.count - 1):
            moved = tuple(eight.seq[pos[n] + (i - 1) * run.period] for n in ops)
            assert group_of.get(moved) == gid, (ops, i)
