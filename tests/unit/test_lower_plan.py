"""KernelPlan -> tile program -> numpy interpreter matches the fp64
reference -- flash attention (plain, causal), split-KV, norm -> GEMM (deferred row scale), gated MLP, a two-pass
kernel, a scaled GEMM, LoRA, a chain of three contractions."""
import numpy as np

from tests.helpers import kernel_graphs as G
from autokernel.kernel.expr import Tensor, Unary, rmax, rsum
from autokernel.kernel.kir import BoundaryTensor, KernelGraph, cta_tiling, derive, gpu_tiling
from autokernel.kernel.lower_ops import lower
from autokernel.kernel.lower_plan import lower_plan
from autokernel.kernel.refeval import random_env, rel_err
from autokernel.kernel.sim import reference
from autokernel.kernel.tsim import simulate


def _kg(g):
    return lower(g, [o.name for o in g.ops], G.no_tiling(g))


def _check(plan, seed=0, stress=False, tol=1e-9):
    kg = plan.kg
    P = lower_plan(plan)
    env = random_env({n: bt.axes for n, bt in kg.inputs.items()}, dict(kg.axes), seed, stress)
    out = simulate(P, env)
    ref = reference(kg, env)
    for name in ref:
        e = rel_err(out[name], ref[name])
        assert e <= tol, f"{name}: rel err {e:.2e}\n{P.describe()}"
    return P


def _plan(kg, grid, serial=()):
    return derive(kg, gpu_tiling(kg.key, grid=grid, serial=serial), cta_tiling(kg.key, consumer_wgs=1))


def test_flash_attention():
    kg = _kg(G.attention_graph(s=64, k=128, h=2, d=16))
    P = _check(_plan(kg, (("s", 32), ("h", 1)), (("k", 32),)))
    _check(_plan(kg, (("s", 32), ("h", 1)), (("k", 32),)), seed=1, stress=True)
    ops = [st.op for st in P.stages[0].body]
    assert ops.count("MMA") == 2 and "FOLD" in ops                    # S = QK^T and O += PV, online softmax


def test_causal_attention():
    kg = _kg(G.attention_graph(s=64, k=64, h=2, d=16, causal=True))
    _check(_plan(kg, (("s", 16), ("h", 1)), (("k", 16),)))


def test_split_kv():
    kg = _kg(G.attention_graph(s=8, k=256, h=4, d=16))
    plan = _plan(kg, (("h", 1), ("k", 64)), (("k", 16),))
    assert plan.split == 4
    P = _check(plan)
    assert P.split == ("k", 4)
    _check(plan, seed=2, stress=True)


def test_norm_gemm_deferred_scale():
    kg = _kg(G.norm_gemm_graph(m=64, e=256, n=64))
    P = _check(_plan(kg, (("m", 32), ("n", 32)), (("e", 64),)))
    assert P.stages[0].post, "rsqrt(sum x^2) is a pulled factor applied after the loop"


def test_gated_mlp():
    kg = _kg(G.gated_mlp_graph(m=64, e=256, f=64))
    P = _check(_plan(kg, (("m", 32), ("f", 32)), (("e", 64),)))
    assert sum(st.op == "MMA" for st in P.stages[0].body) == 2


def test_two_pass():
    S = Tensor("S", ("m", "k"))
    V = Tensor("V", ("k", "n"))
    O = rsum("k", Unary("tanh", S - rmax("k", S)) * V)
    kg = KernelGraph("nd", {"m": 32, "k": 128, "n": 32}, ["m", "k", "n"],
                     {"S": BoundaryTensor("S", ("m", "k")), "V": BoundaryTensor("V", ("k", "n"))}, {"O": O})
    P = _check(_plan(kg, (("m", 16), ("n", 16)), (("k", 32),)))
    assert len(P.stages) == 2


def test_scaled_gemm_and_whole_axes():
    kg = _kg(G.scaled_gemm_graph(m=64, k=128, n=64))
    _check(_plan(kg, (("m", 32), ("n", 32)), (("k", 32),)))
    kg = _kg(G.gemm_graph(m=64, k=64, n=32))
    _check(_plan(kg, (("m", 16), ("n", 16))))
    _check(_plan(kg, (("m", 16), ("n", 16)), (("k", 16),)))


def test_lora():
    """Y = X W + (X A) B: the two k-contractions share the loop; the rank-r one is finished in the epilogue"""
    X, W, A, B = Tensor("X", ("m", "k")), Tensor("W", ("k", "n")), Tensor("A", ("k", "r")), Tensor("B", ("r", "n"))
    Y = rsum("k", X * W) + rsum("r", rsum("k", X * A) * B)
    ins = {"X": ("m", "k"), "W": ("k", "n"), "A": ("k", "r"), "B": ("r", "n")}
    kg = KernelGraph("lora", {"m": 32, "k": 128, "n": 32, "r": 16}, ["m", "k", "n", "r"],
                     {n: BoundaryTensor(n, a) for n, a in ins.items()}, {"Y": Y})
    P = _check(_plan(kg, (("m", 16), ("n", 16)), (("k", 32),)))
    assert sum(st.op == "MMA" for st in P.stages[0].body) == 2 and any(st.op == "MMA" for st in P.epi)


def test_three_contraction_chain():
    """Z = ((X W1) W2) W3 with the intermediate axes whole in the tile"""
    X, W1, W2, W3 = (Tensor("X", ("m", "a")), Tensor("W1", ("a", "b")), Tensor("W2", ("b", "c")), Tensor("W3", ("c", "n")))
    Z = rsum("c", rsum("b", rsum("a", X * W1) * W2) * W3)
    ins = {"X": ("m", "a"), "W1": ("a", "b"), "W2": ("b", "c"), "W3": ("c", "n")}
    kg = KernelGraph("chain3", {"m": 32, "a": 64, "b": 32, "c": 32, "n": 16}, ["m", "a", "b", "c", "n"],
                     {n: BoundaryTensor(n, a) for n, a in ins.items()}, {"Z": Z})
    P = _check(_plan(kg, (("m", 16),), (("a", 16),)))
    assert sum(st.op == "MMA" for st in P.all_stmts()) == 3


def test_every_golden_plan_lowers():
    """the tile program carries exactly the plan's structure: one stage per plan stage, a field per accumulator"""
    kg = _kg(G.attention_graph(s=32, k=64, h=2, d=16, causal=True))
    plan = _plan(kg, (("s", 16), ("h", 1)), (("k", 16),))
    P = lower_plan(plan)
    assert len(P.stages) == len(plan.stages)
    assert [f.name for f in P.stages[0].fields] == [a.name for a in plan.stages[0].contract.accs]
    assert np.isfinite(simulate(P, random_env({n: bt.axes for n, bt in kg.inputs.items()}, dict(kg.axes)))["O"]).all()


def _attn_bwd_graphs(gqa):
    from autokernel.mesh.autodiff import backward
    if gqa:
        from autokernel.workloads.llama import build_gqa
        from autokernel.mesh.ir import Mesh  # noqa: F401
        g = build_gqa(1, 1, 8, 8, 4, 4, 8, (("u", 1),), "t", 2)
    else:
        g = G.attention_graph(s=8, k=8, h=2, d=4, causal=True)
    backward(g)
    fwd = next(o for o in g.ops if o.kind == "attention")
    bwd = next(o for o in g.ops if o.kind == "attention_bwd")
    return g, fwd, bwd


def test_attention_bwd_lowering_matches_finite_differences():
    """dq / dk / dv of the lowered backward (MHA causal and GQA) equal central differences of sum(O * dO) of the
    lowered forward"""
    from autokernel.kernel.refeval import result
    for gqa in (False, True):
        g, fwd, bwd = _attn_bwd_graphs(gqa)
        kf = lower(g, [fwd.name], G.no_tiling(g))
        kb = lower(g, [bwd.name], G.no_tiling(g))
        rng = np.random.default_rng(0)
        env = {n: rng.standard_normal([kf.axes[a] for a in bt.axes]) for n, bt in kf.inputs.items()}
        sizes = dict(kf.axes)
        oname, lname = fwd.outputs
        O = result(kf.outputs[oname], env, kf.order, sizes=sizes)
        Lv = result(kf.stats[lname], env, kf.order, sizes=sizes)
        oax = [a for a in kf.order if a in __import__("autokernel.kernel.expr", fromlist=["axes_of"]).axes_of(kf.outputs[oname])]
        dO = rng.standard_normal(O.shape)

        def loss(e):
            o = result(kf.outputs[oname], e, kf.order, sizes=sizes)
            return float((o * dO).sum())
        # backward inputs in their own storage orders
        q_t, k_t, v_t, o_t, do_t, l_t = bwd.inputs
        benv = {q_t: env[q_t], k_t: env[k_t], v_t: env[v_t]}

        def to_store(arr, from_axes, name):
            to = kb.inputs[name].axes
            return np.transpose(arr, [list(from_axes).index(a) for a in to])
        lax = [a for a in kf.order if a in __import__("autokernel.kernel.expr", fromlist=["axes_of"]).axes_of(kf.stats[lname])]
        benv[o_t] = to_store(O, oax, o_t)
        benv[do_t] = to_store(dO, oax, do_t)
        benv[l_t] = to_store(Lv, lax, l_t)
        grads = {n: result(kb.outputs[n], benv, kb.order, sizes=dict(kb.axes)) for n in kb.outputs}
        for t, gname in zip((q_t, k_t, v_t), bwd.outputs):
            num = np.zeros_like(env[t])
            it = np.nditer(env[t], flags=["multi_index"])
            for _ in it:
                i = it.multi_index
                e1 = {**env, t: env[t].copy()}
                e2 = {**env, t: env[t].copy()}
                e1[t][i] += 1e-6
                e2[t][i] -= 1e-6
                num[i] = (loss(e1) - loss(e2)) / 2e-6
            gax = [a for a in kb.order if a in __import__("autokernel.kernel.expr", fromlist=["axes_of"]).axes_of(kb.outputs[gname])]
            got = np.transpose(grads[gname], [gax.index(a) for a in kf.inputs[t].axes]) if grads[gname].ndim else grads[gname]
            assert rel_err(got, num) < 1e-6, (gqa, gname, rel_err(got, num))


def _rplan(kg, grid, serial=()):
    return derive(kg, gpu_tiling(kg.key, grid=grid, serial=serial), cta_tiling(kg.key, consumer_wgs=1), relaxed=True)


def test_relaxed_attention_bwd_one_kernel():
    """the backward as one kernel -- a loop over query chunks folds dK / dV and writes each
    chunk's dQ (keys whole in the tile)"""
    from autokernel.mesh.autodiff import backward
    g = G.attention_graph(s=32, k=32, h=2, d=8, causal=True)
    backward(g)
    bwd = next(o for o in g.ops if o.kind == "attention_bwd")
    kg = lower(g, [bwd.name], G.no_tiling(g))
    import pytest
    with pytest.raises(Exception):
        derive(kg, gpu_tiling(kg.key, grid=(("h", 1),), serial=(("s", 8),)), cta_tiling(kg.key, consumer_wgs=1))
    P = _check(_rplan(kg, (("h", 1),), (("s", 8),)))
    assert any(st.op == "STORE" for st in P.stages[0].body), "dQ is written per query chunk"


def test_relaxed_concat_loop_and_b_prologue():
    X, W = Tensor("X", ("m", "k")), Tensor("W", ("k", "n"))
    kg = KernelGraph("concat", {"m": 32, "k": 64, "n": 64}, ["m", "k", "n"],
                     {"X": BoundaryTensor("X", ("m", "k")), "W": BoundaryTensor("W", ("k", "n"))},
                     {"Y": rsum("k", X * Unary("exp", W))})            # B side computed: exp(W)
    import pytest
    with pytest.raises(Exception):
        derive(kg, gpu_tiling(kg.key, grid=(("m", 16),), serial=(("n", 16),)), cta_tiling(kg.key, consumer_wgs=1))
    P = _check(_rplan(kg, (("m", 16),), (("n", 16),)))       # n: an output axis looped (concat), k whole
    assert P.stages and not P.stages[0].fields


def test_output_on_inner_loop_axis():
    """an output spatial in an axis that the plan loops only as a stage's inner (nested) loop: stored from the
    enclosing stage's full-extent final in the epilogue (the µGraph import's retiled mha kernels)"""
    from autokernel.kernel.expr import exp
    T2, T1 = Tensor("T2", ("f", "p")), Tensor("T1", ("p", "e"))
    kg = KernelGraph("inner_out", {"f": 4, "p": 32, "e": 16}, ["f", "p", "e"],
                     {"T2": BoundaryTensor("T2", ("f", "p")), "T1": BoundaryTensor("T1", ("p", "e"))},
                     {"O1": rsum("f", exp(T2)), "O2": rsum("f", rsum("p", exp(T2) * T1))})
    plan = derive(kg, gpu_tiling(kg.key, grid=(), serial=(("f", 1), ("p", 8))), cta_tiling(kg.key, consumer_wgs=1), relaxed=True)
    assert any(st.inner for st in plan.stages)
    _check(plan)


def test_r_concat_shared_accumulator():
    """R-CONCAT: Y = X W + (X A) B with both k and r looped -- the r stage folds (X A) B into the field
    of X W (no field of its own, no epilogue add)"""
    X, W, A, B = Tensor("X", ("m", "k")), Tensor("W", ("k", "n")), Tensor("A", ("k", "r")), Tensor("B", ("r", "n"))
    Y = rsum("k", X * W) + rsum("r", rsum("k", X * A) * B)
    ins = {"X": ("m", "k"), "W": ("k", "n"), "A": ("k", "r"), "B": ("r", "n")}
    kg = KernelGraph("lora_c", {"m": 32, "k": 128, "n": 32, "r": 16}, ["m", "k", "n", "r"],
                     {n: BoundaryTensor(n, a) for n, a in ins.items()}, {"Y": Y})
    P = _check(_plan(kg, (("m", 16), ("n", 16)), (("k", 32), ("r", 8))))
    assert len(P.stages) == 2
    k_fields = {f.name for f in P.stages[0].fields}
    r_folds = [st.attr["field"] for st in P.stages[1].body if st.op == "FOLD"]
    assert r_folds and all(f in k_fields for f in r_folds) and not P.stages[1].fields
    assert not any(st.op == "EW" and st.attr.get("fn") == "add" for st in P.epi)


def test_carried_attention_state_resumes_across_programs():
    """tsim runs a carried stage's initial loads (carry_in) and its stores (carry_out): an attention whose keys are
    split over two programs -- the first carries its (max, sum, accumulator) out, the second carries them in and
    finishes -- equals the attention over all keys (a serial ring step's kernel contract)"""
    half = _kg(G.attention_graph(s=32, k=64, h=2, d=16))
    full = _kg(G.attention_graph(s=32, k=128, h=2, d=16))
    gpu = gpu_tiling(half.key, grid=(("s", 32), ("h", 1)), serial=(("k", 32),))
    first = lower_plan(derive(half, gpu, cta_tiling(half.key, consumer_wgs=1), hooks=("carry_out:k",)))
    second = lower_plan(derive(half, gpu, cta_tiling(half.key, consumer_wgs=1), hooks=("carry_in:k",)))
    assert first.stages[0].fields and any(st.op == "LOAD" for st in second.stages[0].pre)
    env = random_env({n: bt.axes for n, bt in full.inputs.items()}, dict(full.axes), seed=3)
    k_axis = {n: bt.axes.index("k") for n, bt in full.inputs.items() if "k" in bt.axes}
    parts = [{n: (np.take(v, range(i * 64, (i + 1) * 64), axis=k_axis[n]) if n in k_axis else v)
              for n, v in env.items()} for i in range(2)]
    carried = simulate(first, parts[0])
    state = {n.replace("carry_out:", "carry_in:"): v for n, v in carried.items() if n.startswith("carry_out:")}
    assert state and set(state) == {n for n in second.kg.inputs if n.startswith("carry_in:")}
    out = simulate(second, {**parts[1], **state})
    ref = reference(full, env)
    for name in ref:
        assert rel_err(out[name], ref[name]) <= 1e-9, name


def test_structurally_equal_reductions_share_one_accumulator():
    """max_v(logits) written twice in a cross-entropy (outside the log and under the exp): one field, one fold, and
    the kernel computes the loss (the structural accumulator names collided: the split plan was Illegal)"""
    import numpy as np
    from autokernel.kernel.refeval import random_env, rel_err
    from autokernel.kernel.sim import reference
    from autokernel.kernel.tsim import simulate
    from tests.helpers.engine_cases import cases
    plan = cases()["ce_pick_split"]
    kg = plan.kg
    program = lower_plan(plan)
    folds = [st for st in program.all_stmts() if st.op == "FOLD"]
    assert len({st.attr["field"] for st in folds}) == len(folds)
    env = random_env({n: bt.axes for n, bt in kg.inputs.items()}, dict(kg.axes), seed=0)
    env["labels"] = np.random.default_rng(0).integers(0, kg.axes["v"], kg.axes["m"]).astype(float)
    env["vid"] = np.arange(kg.axes["v"], dtype=float)
    out, ref = simulate(program, env), reference(kg, env)
    assert all(rel_err(out[n], ref[n]) <= 1e-9 for n in ref)
