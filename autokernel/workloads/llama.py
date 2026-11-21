"""Llama-style prefill layer with a batch axis (the motivation experiment's setting: B sequences, rank r owns
sequence r between sublayers).  Axes: b batch, s tokens (causal), k key positions (= s), e model, h heads, d head
dim (inner), f MLP hidden.  Attention is per sequence (b is a batch axis of the attention op).  MHA (no GQA)."""
from autokernel.mesh.ir import CAUSAL, INNER, Graph, Mesh


def build(L=1, B=8, S=16, e=16, h=8, d=4, f=32, mesh=(("u", 8),), name="llama", kv=None, ends=None):
    """ends: the model's head / tail (workloads/head_tail.py: dict(head=bool, tail=None|'logits'|'loss', vocab=V))"""
    from autokernel.workloads.head_tail import stream_in, stream_out
    if kv is not None and kv != h:
        return build_gqa(L, B, S, e, h, d, f, mesh, name, kv, ends)
    g = Graph(f"{name}_L{L}_B{B}_S{S}_e{e}_h{h}_f{f}", Mesh(tuple(mesh)))
    g.axis("b", B)
    g.axis("s", S, flags=(CAUSAL,))
    g.axis("k", S, flags=(CAUSAL,))
    g.axis("e", e)
    g.axis("h", h)
    g.axis("d", d, flags=(INNER,))
    g.axis("hd", 0, parts=("h", "d"))
    g.axis("f", f)
    stream_in(g, "X0", ("b", "s", "e"), ends)
    x = "X0"
    for l in range(L):
        p = f"_{l}"
        g.param("g1" + p, ("e",))
        for w in ("Wq", "Wk", "Wv"):
            g.param(w + p, ("e", "h", "d"))
        g.param("Wo" + p, ("hd", "e"))
        g.param("g2" + p, ("e",))
        g.param("Wup" + p, ("e", "f"))
        g.param("Wgate" + p, ("e", "f"))
        g.param("Wdown" + p, ("f", "e"))
        g.tensor("Xn" + p, ("b", "s", "e"))
        g.tensor("rstd1" + p, ("b", "s"), dtype="fp32")
        g.op("norm1" + p, "rowwise", (x, "g1" + p), ("Xn" + p, "rstd1" + p),
             spec=dict(fn="rmsnorm", reduce_axis="e", stats=("rstd1" + p,)))
        for q in ("q", "k", "v"):
            g.tensor(q.upper() + p, ("b", "s", "h", "d"))
            g.op(q + p, "einsum", ("Xn" + p, "W" + q + p), (q.upper() + p,), contract=("e",))
        g.tensor("O" + p, ("b", "s", "h", "d"))
        g.tensor("L" + p, ("b", "s", "h"), dtype="fp32")
        g.op("attn" + p, "attention", ("Q" + p, "K" + p, "V" + p), ("O" + p, "L" + p), contract=("k",),
             spec=dict(causal=True, merge={"k": "lse"}, rename={"K" + p: {"s": "k"}, "V" + p: {"s": "k"}},
                       stats=("L" + p,)))
        g.tensor("Y" + p, ("b", "s", "e"))
        g.op("wo" + p, "einsum", ("O" + p, "Wo" + p), ("Y" + p,), contract=("h", "d"))
        g.tensor("X2" + p, ("b", "s", "e"))
        g.op("add1" + p, "elementwise", (x, "Y" + p), ("X2" + p,), spec=dict(fn="add"))
        g.tensor("X2n" + p, ("b", "s", "e"))
        g.tensor("rstd2" + p, ("b", "s"), dtype="fp32")
        g.op("norm2" + p, "rowwise", ("X2" + p, "g2" + p), ("X2n" + p, "rstd2" + p),
             spec=dict(fn="rmsnorm", reduce_axis="e", stats=("rstd2" + p,)))
        g.tensor("H" + p, ("b", "s", "f"))
        g.op("up" + p, "einsum", ("X2n" + p, "Wup" + p), ("H" + p,), contract=("e",))
        g.tensor("G" + p, ("b", "s", "f"))
        g.op("gate" + p, "einsum", ("X2n" + p, "Wgate" + p), ("G" + p,), contract=("e",))
        g.tensor("Ha" + p, ("b", "s", "f"))
        g.op("act" + p, "elementwise", ("G" + p, "H" + p), ("Ha" + p,), spec=dict(fn="silu_mul"))
        g.tensor("Z" + p, ("b", "s", "e"))
        g.op("down" + p, "einsum", ("Ha" + p, "Wdown" + p), ("Z" + p,), contract=("f",))
        nx = f"X{l + 1}"
        g.tensor(nx, ("b", "s", "e"))
        g.op("add2" + p, "elementwise", ("X2" + p, "Z" + p), (nx,), spec=dict(fn="add"))
        x = nx
    stream_out(g, x, ends)
    return g


def build_gqa(L, B, S, e, h, d, f, mesh, name, kv, ends=None):
    from autokernel.workloads.head_tail import stream_in, stream_out
    """grouped-query attention (Llama-3: kv KV heads, h query heads): KV-head axis g, group axis r = h / kv, the query
    heads h = (g r) composite with the KV head leading (sharding h shards g, keeping each group with its K / V)"""
    g = Graph(f"{name}_L{L}_B{B}_S{S}_e{e}_h{h}_kv{kv}_f{f}", Mesh(tuple(mesh)))
    g.axis("b", B)
    g.axis("s", S, flags=(CAUSAL,))
    g.axis("k", S, flags=(CAUSAL,))
    g.axis("e", e)
    g.axis("g", kv)
    g.axis("r", h // kv)
    g.axis("h", 0, parts=("g", "r"))
    g.axis("d", d, flags=(INNER,))
    g.axis("f", f)
    stream_in(g, "X0", ("b", "s", "e"), ends)
    x = "X0"
    for l in range(L):
        p = f"_{l}"
        g.param("g1" + p, ("e",))
        g.param("Wq" + p, ("e", "h", "d"))
        g.param("Wk" + p, ("e", "g", "d"))
        g.param("Wv" + p, ("e", "g", "d"))
        g.param("Wo" + p, ("g", "r", "d", "e"))
        g.param("g2" + p, ("e",))
        g.param("Wup" + p, ("e", "f"))
        g.param("Wgate" + p, ("e", "f"))
        g.param("Wdown" + p, ("f", "e"))
        g.tensor("Xn" + p, ("b", "s", "e"))
        g.tensor("rstd1" + p, ("b", "s"), dtype="fp32")
        g.op("norm1" + p, "rowwise", (x, "g1" + p), ("Xn" + p, "rstd1" + p),
             spec=dict(fn="rmsnorm", reduce_axis="e", stats=("rstd1" + p,)))
        g.tensor("Q" + p, ("b", "s", "h", "d"))
        g.op("q" + p, "einsum", ("Xn" + p, "Wq" + p), ("Q" + p,), contract=("e",))
        for q in ("k", "v"):
            g.tensor(q.upper() + p, ("b", "s", "g", "d"))
            g.op(q + p, "einsum", ("Xn" + p, "W" + q + p), (q.upper() + p,), contract=("e",))
        g.tensor("O" + p, ("b", "s", "h", "d"))
        g.tensor("L" + p, ("b", "s", "h"), dtype="fp32")
        g.op("attn" + p, "attention", ("Q" + p, "K" + p, "V" + p), ("O" + p, "L" + p), contract=("k",),
             spec=dict(causal=True, gqa=True, merge={"k": "lse"}, rename={"K" + p: {"s": "k"}, "V" + p: {"s": "k"}},
                       stats=("L" + p,)))
        g.tensor("Y" + p, ("b", "s", "e"))
        g.op("wo" + p, "einsum", ("O" + p, "Wo" + p), ("Y" + p,), contract=("g", "r", "d"))
        g.tensor("X2" + p, ("b", "s", "e"))
        g.op("add1" + p, "elementwise", (x, "Y" + p), ("X2" + p,), spec=dict(fn="add"))
        g.tensor("X2n" + p, ("b", "s", "e"))
        g.tensor("rstd2" + p, ("b", "s"), dtype="fp32")
        g.op("norm2" + p, "rowwise", ("X2" + p, "g2" + p), ("X2n" + p, "rstd2" + p),
             spec=dict(fn="rmsnorm", reduce_axis="e", stats=("rstd2" + p,)))
        g.tensor("H" + p, ("b", "s", "f"))
        g.op("up" + p, "einsum", ("X2n" + p, "Wup" + p), ("H" + p,), contract=("e",))
        g.tensor("G" + p, ("b", "s", "f"))
        g.op("gate" + p, "einsum", ("X2n" + p, "Wgate" + p), ("G" + p,), contract=("e",))
        g.tensor("Ha" + p, ("b", "s", "f"))
        g.op("act" + p, "elementwise", ("G" + p, "H" + p), ("Ha" + p,), spec=dict(fn="silu_mul"))
        g.tensor("Z" + p, ("b", "s", "e"))
        g.op("down" + p, "einsum", ("Ha" + p, "Wdown" + p), ("Z" + p,), contract=("f",))
        nx = f"X{l + 1}"
        g.tensor(nx, ("b", "s", "e"))
        g.op("add2" + p, "elementwise", ("X2" + p, "Z" + p), (nx,), spec=dict(fn="add"))
        x = nx
    stream_out(g, x, ends)
    return g
