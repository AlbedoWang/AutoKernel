"""W1: a stack of L pre-norm transformer layers (attention + gated MLP) as an ir.Graph.

Axes: s tokens (causal), e model, h heads, d head dim (inner), f MLP hidden, k key positions (= s, the
attention op reads K/V with s renamed to k).  Params: Wq/Wk/Wv[e,h,d], Wo[hd,e] (hd composite of h,d),
Wup/Wgate[e,f], Wdown[f,e], g1/g2[e].  Residual stream X_l -> X_{l+1}.
"""


from autokernel.mesh.ir import CAUSAL, INNER, Graph, Mesh  # noqa: E402


def build(L=1, M=8192, e=4096, h=32, d=128, f=16384, mesh=(("u", 2),), gated=True, name="w1"):
    g = Graph(f"{name}_L{L}_M{M}_e{e}_h{h}_f{f}", Mesh(tuple(mesh)))
    g.axis("s", M, flags=(CAUSAL,))
    g.axis("k", M, flags=(CAUSAL,))
    g.axis("e", e)
    g.axis("h", h)
    g.axis("d", d, flags=(INNER,))
    g.axis("hd", 0, parts=("h", "d"))
    g.axis("f", f)
    g.tensor("X0", ("s", "e"), role="input")
    x = "X0"
    for l in range(L):
        p = f"_{l}"
        g.param("g1" + p, ("e",))
        g.param("Wq" + p, ("e", "h", "d"))
        g.param("Wk" + p, ("e", "h", "d"))
        g.param("Wv" + p, ("e", "h", "d"))
        g.param("Wo" + p, ("hd", "e"))
        g.param("g2" + p, ("e",))
        g.param("Wup" + p, ("e", "f"))
        if gated:
            g.param("Wgate" + p, ("e", "f"))
        g.param("Wdown" + p, ("f", "e"))
        # attention block
        g.tensor("Xn" + p, ("s", "e"))
        g.tensor("rstd1" + p, ("s",), dtype="fp32")
        g.op("norm1" + p, "rowwise", (x, "g1" + p), ("Xn" + p, "rstd1" + p),
             spec=dict(fn="rmsnorm", reduce_axis="e", stats=("rstd1" + p,)))
        for q in ("q", "k", "v"):
            g.tensor(q.upper() + p, ("s", "h", "d"))
            g.op(q + p, "einsum", ("Xn" + p, "W" + q + p), (q.upper() + p,), contract=("e",))
        g.tensor("O" + p, ("s", "h", "d"))
        g.tensor("L" + p, ("s", "h"), dtype="fp32")
        g.op("attn" + p, "attention", ("Q" + p, "K" + p, "V" + p), ("O" + p, "L" + p), contract=("k",),
             spec=dict(causal=True, merge={"k": "lse"}, rename={"K" + p: {"s": "k"}, "V" + p: {"s": "k"}},
                       stats=("L" + p,)))
        g.tensor("Y" + p, ("s", "e"))
        g.op("wo" + p, "einsum", ("O" + p, "Wo" + p), ("Y" + p,), contract=("h", "d"))
        g.tensor("X2" + p, ("s", "e"))
        g.op("add1" + p, "elementwise", (x, "Y" + p), ("X2" + p,), spec=dict(fn="add"))
        # MLP block
        g.tensor("X2n" + p, ("s", "e"))
        g.tensor("rstd2" + p, ("s",), dtype="fp32")
        g.op("norm2" + p, "rowwise", ("X2" + p, "g2" + p), ("X2n" + p, "rstd2" + p),
             spec=dict(fn="rmsnorm", reduce_axis="e", stats=("rstd2" + p,)))
        g.tensor("H" + p, ("s", "f"))
        g.op("up" + p, "einsum", ("X2n" + p, "Wup" + p), ("H" + p,), contract=("e",))
        if gated:
            g.tensor("G" + p, ("s", "f"))
            g.op("gate" + p, "einsum", ("X2n" + p, "Wgate" + p), ("G" + p,), contract=("e",))
            g.tensor("Ha" + p, ("s", "f"))
            g.op("act" + p, "elementwise", ("G" + p, "H" + p), ("Ha" + p,), spec=dict(fn="silu_mul"))
        else:
            g.tensor("Ha" + p, ("s", "f"))
            g.op("act" + p, "elementwise", ("H" + p,), ("Ha" + p,), spec=dict(fn="silu"))
        g.tensor("Z" + p, ("s", "e"))
        g.op("down" + p, "einsum", ("Ha" + p, "Wdown" + p), ("Z" + p,), contract=("f",))
        nx = f"X{l + 1}"
        g.tensor(nx, ("s", "e"))
        g.op("add2" + p, "elementwise", ("X2" + p, "Z" + p), (nx,), spec=dict(fn="add"))
        x = nx
    g.outputs = [x]
    return g


if __name__ == "__main__":
    g = build(L=1)
    for o in g.ops:
        print(f"{o.name:10s} {o.kind:12s} {o.inputs} -> {o.outputs}  iter={o.iter_axes} contract={o.contract_axes}")
    print(g.key())
