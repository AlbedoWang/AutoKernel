"""cases.py and check.py on the small instance (the structure test also builds the full one)."""
import math

import pytest

from workloads.cases import MESHES, case, leaves
from autokernel.compiler.check import check
from autokernel.compiler.ir.tasks import Box, Compute, Merge, Move, TaskGraph as Plan

FLAT, A2B4 = MESHES[0], MESHES[1]
W = math.prod(n for _, n in FLAT)
KEY = "s_k"                 # the attention's key axis (the traced graph's name for the keys' sequence axis)


def _form(c):
    """the case with every name the e-graph generates (classes, e-nodes, their tensors, its axes: content hashes that
    depend on the sizes, e.g. a packed weight's direct-sum axis) replaced by its index of first appearance"""
    keep = set(c.traced.tensors) | {op.name for op in c.traced.ops} | set(c.traced.axes)
    ids = {}

    def n(x):
        return x if x in keep else ids.setdefault(x, f"#{len(ids)}")

    def ns(xs):
        return tuple(map(n, xs))
    g, ops, tensors = c.g, [], {}
    for name in c.ops:
        op = g.op_by_name(name)
        ops.append((n(name), op.kind, ns(op.inputs), ns(op.outputs), ns(op.iter_axes), ns(op.contract_axes),
                    [(n(t), sorted((n(a), n(b)) for a, b in v.items())) for t, v in op.spec.get("rename", {}).items()],
                    ns(op.stats)))
        tensors.update((n(t), (ns(g.tensors[t].axes), g.tensors[t].dtype)) for t in (*op.inputs, *op.outputs))
    return (ops, tensors, {n(a): (ns(x.parts), x.flags, ns(x.sum_of)) for a, x in g.axes.items()},
            {n(k): tuple(map(n, v)) for k, v in c.alternatives.items()}, {n(k): n(v) for k, v in c.choice.items()},
            tuple(map(n, c.inputs)), tuple(map(n, c.outputs)), tuple(map(n, c.params)))


def _computed(c):
    """the ops case.choice computes for the outputs, in topological order"""
    need, todo = set(), list(c.outputs)
    while todo:
        n = c.choice.get(todo.pop())
        if n is not None and n not in need:
            need.add(n)
            todo.extend(c.g.op_by_name(n).inputs)
    return [n for n in c.ops if n in need]


def _on_device0(c, body, end, scatter=lambda r: r):
    """a plan on device 0: the inputs gathered at step 0, then `body`, output block r sent to device scatter(r) at
    step `end`"""
    ins, outs = c.io(FLAT)
    p = Plan(c.name, FLAT, inputs={**ins, **{w: [(0, Box())] for w in c.params}}, outputs=outs)
    p.tasks = [Move(t, b, r, 0, 0) for t, ps in ins.items() for r, b in ps if r] + body
    p.tasks += [Move(t, b, 0, scatter(r), end) for t, ps in outs.items() for r, b in ps if scatter(r)]
    return p


def _one_device(c, scatter=lambda r: r):
    return _on_device0(c, [Compute(0, n, Box(), 1, n) for n in _computed(c)], 2, scatter)


def _split_attention(remote=False, twice=False, cut_inner=False):
    """llama_prefill_attention on device 0 with the attention computed in two halves of its key axis and merged (the online softmax
    contract).  remote: the second half on device 1, the first half's partial moved there and merged there, the
    attention output moved back; twice: the first half computed twice; cut_inner: the first half also cut over the
    attention's other contract axis"""
    c = case("llama_prefill_attention")
    g, ops = c.g, _computed(c)
    att, = (g.op_by_name(n) for n in ops if g.op_by_name(n).kind == "attention")
    i, outs, n = ops.index(att.name), [c.class_of[o] for o in att.outputs], g.axes[KEY].size
    value, = {t for o in ops[i + 1:] for t in g.op_by_name(o).inputs} & set(outs)
    inner, = (a for a in att.contract_axes if a != KEY)
    halves = [Box.of(**{KEY: [(0, n // 2)]}), Box.of(**{KEY: [(n // 2, n)]})]
    first = Box.of(**{KEY: [(0, n // 2)], inner: [(0, g.axes[inner].size // 2)]}) if cut_inner else halves[0]
    body = [Compute(0, o, Box(), 1, o) for o in ops[:i]] + [Compute(0, att.name, first, 1, "att")] * (1 + twice)
    if remote:
        keys = Box.of(s=[(n // 2, n)])
        body += [Move(t, keys if att.spec["rename"].get(t, {}).get("s") == KEY else Box(), 0, 1, 2) for t in att.inputs]
        body += [Move(t, Box(), 0, 1, 2, coverage=halves[0]) for t in outs]
        body += [Compute(1, att.name, halves[1], 3, "att")] + [Merge(1, t, Box(), 3, "att") for t in outs]
        body += [Move(value, Box(), 1, 0, 4)]
        step = 5
    else:
        body += [Compute(0, att.name, halves[1], 1, "att")] + [Merge(0, t, Box(), 1, "att") for t in outs]
        step = 1
    body += [Compute(0, o, Box(), step, o) for o in ops[i + 1:]]
    return c, _on_device0(c, body, step + 1)


@pytest.mark.parametrize("name", ["llama_prefill_attention", "llama_prefill_mlp", "llama_prefill"])
def test_small_stands_for_full(name):
    assert _form(case(name)) == _form(case(name, "full"))


@pytest.mark.parametrize("name", ["llama_prefill_attention", "llama_prefill_mlp", "llama_prefill"])
def test_one_device(name):
    rep = check(case(name), _one_device(case(name)))
    assert rep.ok, rep


def test_sequence_parallel_mlp():
    c = case("llama_prefill_mlp")
    ins, outs = c.io(FLAT)
    p = Plan(c.name, FLAT, inputs={**ins, **{w: [(r, Box()) for r in range(W)] for w in c.params}}, outputs=outs)
    p.tasks = [Compute(r, n, b, 0, n) for r, b in ins[c.inputs[0]] for n in _computed(c)]
    rep = check(c, p)
    assert rep.ok, rep


@pytest.mark.parametrize("remote", [False, True])
def test_attention_split_over_keys(remote):
    rep = check(*_split_attention(remote))
    assert rep.ok, rep


def _part(size, n, i):
    return [(i * size // n, (i + 1) * size // n)]


def _head_parallel(ring=False):
    """llama_prefill_attention on the flat mesh: the inputs all-gathered, device r computes the query heads of its block of the two head
    axes (the second split as far as the mesh allows, the first over the remaining devices), with their key / value
    heads, through the output projection, whose partial over the head axes (two contract axes, nested sums) is
    reduce-scattered over the sequence: directly, or around the ring (hop t forwards a block's accumulator of t
    devices' heads, a union of head blocks that is not a box)"""
    c = case("llama_prefill_attention")
    g, (ins, outs) = c.g, c.io(FLAT)
    (out,), ops = c.outputs, _computed(c)
    last = c.choice[out]
    proj, = (c.choice[t] for t in g.op_by_name(last).inputs if t not in ins)
    part = c.class_of[g.op_by_name(proj).outputs[0]]
    h0, h1 = (a for a in g.op_by_name(proj).contract_axes if not g.axes[a].has("inner"))
    n1 = math.gcd(W, g.axes[h1].size)

    def head(d):
        i0, i1 = divmod(d % W, n1)
        return {h0: _part(g.axes[h0].size, W // n1, i0), h1: _part(g.axes[h1].size, n1, i1)}
    blocks = dict(outs[out])
    p = Plan(c.name, FLAT, inputs=dict(ins), outputs=outs)
    for r in range(W):
        for w in c.params:
            p.inputs.setdefault(w, []).append((r, Box.of(**{a: iv for a, iv in head(r).items() if a in leaves(g, w)})))
        p.tasks += [Move(t, b, q, r, 0) for t, ps in ins.items() for q, b in ps if q != r]
        p.tasks += [Compute(r, n, Box.of(**{a: iv for a, iv in head(r).items() if a in g.op_by_name(n).iter_axes}),
                            1, n) for n in ops if n != last]
        if ring:
            for t in range(1, W):
                cover = tuple(Box.of(**head(r - i)) for i in range(t))
                p.tasks += [Move(part, blocks[(r - t) % W], r, (r + 1) % W, 2 * t, coverage=cover),
                            Merge((r + 1) % W, part, blocks[(r - t) % W], 2 * t + 1, "rs")]
        else:
            p.tasks += [Move(part, b, r, q, 2, coverage=Box.of(**head(r))) for q, b in blocks.items() if q != r]
            p.tasks.append(Merge(r, part, blocks[r], 3, "rs"))
        p.tasks.append(Compute(r, last, blocks[r], 2 * W if ring else 3, last))
    return c, p


def _zigzag_ring(skip_diagonal=False):
    """llama_prefill_attention on the flat mesh with the attention as a zigzag causal ring: device r of W owns query / key chunks r and
    2W - 1 - r of 2W, the key / value chunks travel one device per step, the blocks whose keys all follow every
    query are not computed, and each step's partials are merged into each query chunk's accumulator;
    skip_diagonal: the partly masked diagonal blocks are not computed either"""
    c = case("llama_prefill_attention")
    g, (ins, outs) = c.g, c.io(FLAT)
    ops = _computed(c)
    att, = (g.op_by_name(n) for n in ops if g.op_by_name(n).kind == "attention")
    i, made = ops.index(att.name), [c.class_of[o] for o in att.outputs]
    kv = [t for t in att.inputs if att.spec["rename"].get(t, {}).get("s") == KEY]
    n = g.axes["s"].size // (2 * W)

    def chunks(*js):
        return Box.of(s=[(j * n, (j + 1) * n) for j in js])

    def owner(j):
        return min(j, 2 * W - 1 - j)
    p = Plan(c.name, FLAT, inputs={**ins, **{w: [(r, Box()) for r in range(W)] for w in c.params}}, outputs=outs)
    p.tasks = [Move(t, chunks(j), j // 2, owner(j), 0) for t in ins for j in range(2 * W) if j // 2 != owner(j)]
    for r in range(W):
        p.tasks += [Compute(r, o, chunks(r, 2 * W - 1 - r), 1, o) for o in ops[:i]]
        for t in range(W):
            src = (r - t) % W
            if t:
                p.tasks += [Move(x, chunks(src, 2 * W - 1 - src), (r - 1) % W, r, 1 + t) for x in kv]
            for q in (r, 2 * W - 1 - r):
                keys = [k for k in (src, 2 * W - 1 - src) if k < q or k == q and not skip_diagonal]
                p.tasks += [Compute(r, att.name, Box.of(s=[(q * n, (q + 1) * n)], **{KEY: [(k * n, (k + 1) * n)]}),
                                    2 + t, "att") for k in keys]
                p.tasks += [Merge(r, x, chunks(q), 2 + t, "att") for x in made if keys]
        p.tasks += [Compute(r, o, chunks(r, 2 * W - 1 - r), 2 + W, o) for o in ops[i + 1:]]
    p.tasks += [Move(t, chunks(j), owner(j), j // 2, 3 + W) for t in outs for j in range(2 * W) if j // 2 != owner(j)]
    return c, p


@pytest.mark.parametrize("ring", [False, True])
def test_head_parallel_attention_block(ring):
    rep = check(*_head_parallel(ring))
    assert rep.ok, rep


def test_zigzag_causal_ring_attention():
    rep = check(*_zigzag_ring())
    assert rep.ok, rep


def test_tensor_and_sequence_parallel_mlp_on_2d_mesh():
    """llama_prefill_mlp on ((a, 2), (b, 4)): device (a, b) gathers the token blocks of the ranks sharing its b, runs the MLP on them
    over part a of the intermediate axis, and reduce-scatters the down projection's partial over a"""
    c = case("llama_prefill_mlp")
    g, ins, outs = c.g, *c.io(A2B4)
    (res,), (out,) = c.inputs, c.outputs
    ops, last = _computed(c), c.choice[out]
    hidden, = (a for a in leaves(g, out) if a != "s")
    f, = {a for n in ops for a in g.op_by_name(n).contract_axes if a != hidden}
    down, = (n for n in ops if f in g.op_by_name(n).contract_axes)
    partial = c.class_of[g.op_by_name(down).outputs[0]]
    tokens = {r: dict(b.ranges)["s"] for r, b in ins[res]}
    (_, na), (_, nb) = A2B4
    p = Plan(c.name, A2B4, inputs=dict(ins), outputs=outs)
    for r in range(na * nb):
        a, b = divmod(r, nb)
        group = [x * nb + b for x in range(na)]
        share = Box.of(**{f: _part(g.axes[f].size, na, a)})
        rows = [iv for q in group for iv in tokens[q]]
        for w in c.params:
            p.inputs.setdefault(w, []).append((r, share if f in leaves(g, w) else Box()))
        p.tasks += [Move(res, Box.of(s=tokens[r]), r, q, 0) for q in group if q != r]
        p.tasks += [Compute(r, n, Box.of(s=rows, **dict(share.ranges)) if f in g.op_by_name(n).iter_axes
                            else Box.of(s=rows), 1, n) for n in ops if n != last]
        p.tasks += [Move(partial, Box.of(s=tokens[q]), r, q, 2, coverage=share) for q in group if q != r]
        p.tasks += [Merge(r, partial, Box.of(s=tokens[r]), 3, "rs"), Compute(r, last, Box.of(s=tokens[r]), 3, last)]
    rep = check(c, p)
    assert rep.ok, rep


def _missing_move():
    c = case("llama_prefill_mlp")
    p = _one_device(c)
    p.tasks = [t for t in p.tasks if not (isinstance(t, Move) and t.step == 0 and t.src == 3)]
    return c, p


@pytest.mark.parametrize("plan, violation", [
    (_missing_move, "V2"),
    (lambda: _split_attention(twice=True), "V1"),
    (lambda: (case("llama_prefill_mlp"), _one_device(case("llama_prefill_mlp"), lambda r: (r + 1) % W)), "V4"),
    (lambda: _split_attention(cut_inner=True), "unsupported"),
    (lambda: _zigzag_ring(skip_diagonal=True), "V2"),
], ids=["missing_move", "partial_twice", "wrong_placement", "partial_over_two_axes", "kept_block_skipped"])
def test_invalid_plans_are_reported(plan, violation):
    rep = check(*plan())
    assert violation in rep.violations and not rep.ok, rep
