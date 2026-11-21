"""Layer stacks of whole models for the periodic solve (search/periodic.py, tools/solve_model.py).  Every builder names
layer l's ops / tensors / parameters with the suffix _l and the residual stream between layers X{l} -> X{l+1}, so one
solved layer renames into any layer.

  llama         Llama-3 prefill layers (workloads/llama.py; B sequences x S tokens, GQA)
  llama_decode  Llama-3 decode step: B requests, one token each, attending to an N-token KV cache per layer (the caches
                are resident state: heads / requests / positions sharding is the residency choice); the W4 layer of
                workloads/single_op.py, stacked"""
from autokernel.mesh.ir import INNER, Graph, Mesh
from autokernel.workloads.head_tail import stream_in, stream_out


def llama_decode(L=1, B=8, N=8192, e=4096, h=32, kv=8, d=128, f=14336, mesh=(("u", 8),), name="llama_decode", ends=None):
    """query rows s = the h / kv heads of a KV head's group; head axis h = (KV heads g, requests b) composite, the KV
    head leading (sharding h shards the KV heads, keeping each group with its cache)"""
    g = Graph(f"{name}_L{L}_B{B}_N{N}_e{e}_h{h}_kv{kv}_f{f}", Mesh(tuple(mesh)))
    g.axis("b", B)
    g.axis("e", e)
    g.axis("g", kv)
    g.axis("s", h // kv)
    g.axis("d", d, flags=(INNER,))
    g.axis("k", N)
    g.axis("f", f)
    g.axis("h", 0, parts=("g", "b"))
    stream_in(g, "X0", ("b", "e"), ends)
    x = "X0"
    for l in range(L):
        p = f"_{l}"
        for w, ax in (("g1", ("e",)), ("Wq", ("e", "g", "s", "d")), ("Wo", ("g", "s", "d", "e")), ("g2", ("e",)),
                      ("Wup", ("e", "f")), ("Wgate", ("e", "f")), ("Wdown", ("f", "e")),
                      ("Kc", ("h", "k", "d")), ("Vc", ("h", "k", "d"))):
            g.param(w + p, ax)
        g.tensor("Xn" + p, ("b", "e"))
        g.tensor("rstd1" + p, ("b",), dtype="fp32")
        g.op("norm1" + p, "rowwise", (x, "g1" + p), ("Xn" + p, "rstd1" + p),
             spec=dict(fn="rmsnorm", reduce_axis="e", stats=("rstd1" + p,)))
        g.tensor("Q" + p, ("h", "s", "d"))
        g.op("q" + p, "einsum", ("Xn" + p, "Wq" + p), ("Q" + p,), contract=("e",))
        g.tensor("O" + p, ("h", "s", "d"))
        g.tensor("L" + p, ("h", "s"), dtype="fp32")
        g.op("attn" + p, "attention", ("Q" + p, "Kc" + p, "Vc" + p), ("O" + p, "L" + p), contract=("k",),
             spec=dict(causal=False, merge={"k": "lse"}, stats=("L" + p,)))
        g.tensor("Y" + p, ("b", "e"))
        g.op("wo" + p, "einsum", ("O" + p, "Wo" + p), ("Y" + p,), contract=("g", "s", "d"))
        g.tensor("X2" + p, ("b", "e"))
        g.op("add1" + p, "elementwise", (x, "Y" + p), ("X2" + p,), spec=dict(fn="add"))
        g.tensor("X2n" + p, ("b", "e"))
        g.tensor("rstd2" + p, ("b",), dtype="fp32")
        g.op("norm2" + p, "rowwise", ("X2" + p, "g2" + p), ("X2n" + p, "rstd2" + p),
             spec=dict(fn="rmsnorm", reduce_axis="e", stats=("rstd2" + p,)))
        g.tensor("H" + p, ("b", "f"))
        g.op("up" + p, "einsum", ("X2n" + p, "Wup" + p), ("H" + p,), contract=("e",))
        g.tensor("G" + p, ("b", "f"))
        g.op("gate" + p, "einsum", ("X2n" + p, "Wgate" + p), ("G" + p,), contract=("e",))
        g.tensor("Ha" + p, ("b", "f"))
        g.op("act" + p, "elementwise", ("G" + p, "H" + p), ("Ha" + p,), spec=dict(fn="silu_mul"))
        g.tensor("Z" + p, ("b", "e"))
        g.op("down" + p, "einsum", ("Ha" + p, "Wdown" + p), ("Z" + p,), contract=("f",))
        nx = f"X{l + 1}"
        g.tensor(nx, ("b", "e"))
        g.op("add2" + p, "elementwise", ("X2" + p, "Z" + p), (nx,), spec=dict(fn="add"))
        x = nx
    stream_out(g, x, ends)
    return g


DSV2_LITE = dict(e=2048, H=16, DN=128, DR=64, DV=128, KVR=512, f_dense=10944, E=64, topk=6, f_exp=1408, shared=2)


def dsv2lite_decode(L=1, B=32, N=8192, mesh=(("u", 8),), first_dense=True, seed=0, name="dsv2lite_decode", variant="abs",
                    ends=None, **over):
    """DeepSeek-V2-Lite decode step: B requests, one token each.  Attention: MLA in its absorbed form (variant 'abs',
    workloads/mla.py: latent + rope caches per layer, value in the latent space, two-part scores) or as written ('asw':
    per-head decompressed K (nope + rope) and V caches, multi-head attention); MLP: layer 0 dense (gated,
    f_dense) when first_dense, the others MoE (E experts x f_exp, top-k routed, `shared` shared experts as one dense gated
    MLP).  The requests are the attention's batch axis h and the experts' token axis; the routing (one index / weight
    input per layer) is uniform random with `seed` (no trace of this model).  Names: layer l's ops / tensors / params
    carry _l, the residual stream X{l} -> X{l+1}."""
    import math

    import numpy as np

    from autokernel.mesh.ir import ROUTED
    from autokernel.workloads.mla import MSCALE
    from autokernel.workloads.moe_layer import routing_capacity
    c = dict(DSV2_LITE, **over)
    e, H, DR, KVR, E, topk = c["e"], c["H"], c["DR"], c["KVR"], c["E"], c["topk"]
    W = math.prod(n for _, n in mesh)
    if variant not in ("abs", "asw"):
        raise KeyError(variant)
    tok = "h" if variant == "abs" else "b"           # the requests: the attention's batch axis and the experts' tokens
    g = Graph(f"{name}_{variant}_L{L}_B{B}_N{N}" + ("" if first_dense else "_moe"), Mesh(tuple(mesh)))
    rng = np.random.default_rng(seed)
    moe_layers = [l for l in range(L) if not (first_dense and l == 0)]
    idx = {l: np.stack([rng.permutation(E)[:topk] for _ in range(B)]).astype("int32") for l in moe_layers}
    g.meta = dict(topk=topk, experts=E, token_axis=tok, topk_axis="tk",
                  idx={f"idx_{l}": v for l, v in idx.items()},
                  cap_rows=W * max((routing_capacity(v, B, E, W) for v in idx.values()), default=64))
    if variant == "abs":
        g.axis("h", B)                                 # requests: attention batch, expert token axis
        g.axis("s", H)                                 # the heads are the query rows of one shared latent "KV head"
        g.axis("d", KVR, flags=(INNER,))
        g.axis("r", DR, flags=(INNER,))
    else:
        g.axis("b", B)                                 # requests
        g.axis("g", H)                                 # heads
        g.axis("s", 1)                                 # one query row per (head, request)
        g.axis("d", c["DN"] + DR, flags=(INNER,))
        g.axis("v", c["DV"], flags=(INNER,))
        g.axis("h", 0, parts=("g", "b"))
    g.axis("k", N)
    g.axis("e", e)
    g.axis("f", c["f_dense"])
    g.axis("fs", c["shared"] * c["f_exp"])
    g.axis("fx", c["f_exp"])
    g.axis("x", E, flags=(ROUTED,))
    g.axis("tk", topk)
    scale = (c["DN"] + DR) ** -0.5 * MSCALE * MSCALE
    stream_in(g, "X0", (tok, "e"), ends)
    x = "X0"
    for l in range(L):
        p = f"_{l}"
        g.param("g1" + p, ("e",))
        g.param("g2" + p, ("e",))
        g.tensor("Xn" + p, (tok, "e"))
        g.tensor("rstd1" + p, (tok,), dtype="fp32")
        g.op("norm1" + p, "rowwise", (x, "g1" + p), ("Xn" + p, "rstd1" + p), spec=dict(fn="rmsnorm", reduce_axis="e", stats=("rstd1" + p,)))
        if variant == "abs":
            for w, ax in (("Wqn", ("e", "s", "d")), ("Wqr", ("e", "s", "r")), ("Cn", ("h", "k", "d")), ("Cr", ("h", "k", "r")),
                          ("Wov", ("s", "d", "e"))):
                g.param(w + p, ax)
            for t, w, ax in (("Qn", "Wqn", "d"), ("Qr", "Wqr", "r")):
                g.tensor(t + p, ("h", "s", ax))
                g.op(t.lower() + p, "einsum", ("Xn" + p, w + p), (t + p,), contract=("e",))
            g.tensor("O" + p, ("h", "s", "d"))
            g.tensor("L" + p, ("h", "s"), dtype="fp32")
            g.op("attn" + p, "attention", ("Qn" + p, "Cn" + p, "Cn" + p, "Qr" + p, "Cr" + p), ("O" + p, "L" + p), contract=("k",),
                 spec=dict(causal=False, merge={"k": "lse"}, stats=("L" + p,), scale=scale, score_parts=((3, 4),)))
            g.tensor("Y" + p, (tok, "e"))
            g.op("wo" + p, "einsum", ("O" + p, "Wov" + p), ("Y" + p,), contract=("s", "d"))
        else:
            for w, ax in (("Wq", ("e", "g", "s", "d")), ("Kc", ("h", "k", "d")), ("Vc", ("h", "k", "v")),
                          ("Wo", ("g", "s", "v", "e"))):
                g.param(w + p, ax)
            g.tensor("Q" + p, ("h", "s", "d"))
            g.op("q" + p, "einsum", ("Xn" + p, "Wq" + p), ("Q" + p,), contract=("e",))
            g.tensor("O" + p, ("h", "s", "v"))
            g.tensor("L" + p, ("h", "s"), dtype="fp32")
            g.op("attn" + p, "attention", ("Q" + p, "Kc" + p, "Vc" + p), ("O" + p, "L" + p), contract=("k",),
                 spec=dict(causal=False, merge={"k": "lse"}, stats=("L" + p,), scale=scale))
            g.tensor("Y" + p, (tok, "e"))
            g.op("wo" + p, "einsum", ("O" + p, "Wo" + p), ("Y" + p,), contract=("g", "s", "v"))
        g.tensor("X2" + p, (tok, "e"))
        g.op("add1" + p, "elementwise", (x, "Y" + p), ("X2" + p,), spec=dict(fn="add"))
        g.tensor("X2n" + p, (tok, "e"))
        g.tensor("rstd2" + p, (tok,), dtype="fp32")
        g.op("norm2" + p, "rowwise", ("X2" + p, "g2" + p), ("X2n" + p, "rstd2" + p), spec=dict(fn="rmsnorm", reduce_axis="e", stats=("rstd2" + p,)))

        def dense(tag, fa):
            for w, ax in (("Wup", ("e", fa)), ("Wgate", ("e", fa)), ("Wdown", (fa, "e"))):
                g.param(w + tag + p, ax)
            for t in ("H", "G", "Ha"):
                g.tensor(t + tag + p, (tok, fa))
            g.op("up" + tag + p, "einsum", ("X2n" + p, "Wup" + tag + p), ("H" + tag + p,), contract=("e",))
            g.op("gate" + tag + p, "einsum", ("X2n" + p, "Wgate" + tag + p), ("G" + tag + p,), contract=("e",))
            g.op("act" + tag + p, "elementwise", ("G" + tag + p, "H" + tag + p), ("Ha" + tag + p,), spec=dict(fn="silu_mul"))
            g.tensor("Z" + tag + p, (tok, "e"))
            g.op("down" + tag + p, "einsum", ("Ha" + tag + p, "Wdown" + tag + p), ("Z" + tag + p,), contract=(fa,))
            return "Z" + tag + p
        if l not in moe_layers:
            z = dense("", "f")
        else:
            zs = dense("s", "fs")                        # the shared experts
            g.tensor("idx" + p, (tok, "tk"), dtype="int32", role="input")
            g.tensor("wts" + p, (tok, "tk"), role="input")
            for w, ax in (("We_up", ("x", "e", "fx")), ("We_gate", ("x", "e", "fx")), ("We_down", ("x", "fx", "e"))):
                g.param(w + p, ax)
            spec = dict(token_axis=tok, expert_axis="x", index="idx" + p, hist="hist", topk_axis="tk")
            for t in ("He", "Ge", "Hae"):
                g.tensor(t + p, (tok, "tk", "fx"))
            g.op("eup" + p, "grouped_einsum", ("X2n" + p, "We_up" + p, "idx" + p), ("He" + p,), contract=("e",), spec=spec)
            g.op("egate" + p, "grouped_einsum", ("X2n" + p, "We_gate" + p, "idx" + p), ("Ge" + p,), contract=("e",), spec=spec)
            g.op("eact" + p, "elementwise", ("Ge" + p, "He" + p), ("Hae" + p,), spec=dict(fn="silu_mul"))
            g.tensor("Ze" + p, (tok, "tk", "e"))
            g.op("edown" + p, "grouped_einsum", ("Hae" + p, "We_down" + p, "idx" + p), ("Ze" + p,), contract=("fx",), spec=spec)
            g.tensor("Zc" + p, (tok, "e"))
            g.op("combine" + p, "einsum", ("Ze" + p, "wts" + p), ("Zc" + p,), contract=("tk",))
            g.tensor("Z" + p, (tok, "e"))
            g.op("zsum" + p, "elementwise", (zs, "Zc" + p), ("Z" + p,), spec=dict(fn="add"))
            z = "Z" + p
        nx = f"X{l + 1}"
        g.tensor(nx, (tok, "e"))
        g.op("add2" + p, "elementwise", ("X2" + p, z), (nx,), spec=dict(fn="add"))
        x = nx
    stream_out(g, x, ends)
    return g
