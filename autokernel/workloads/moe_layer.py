"""W3: a MoE transformer layer (attention + top-k routed experts) as an ir.Graph.

Routing is an input (expert ids `idx[s, k]` and gate weights `wts[s, k]` from a router evaluated outside the
graph); the token axis `t = (s k)` is flagged routed: a grouped einsum tiled over the expert axis `x`
requires its token operands in `S(t, Routed(hist))`, which the reshard table turns into Dispatch / Combine.
Experts: `We_up[x, e, f]`, `We_gate[x, e, f]`, `We_down[x, f, e]`.  The combine (weighted sum over k) is a
linear einsum over the k axis of the routed activations.  The routing index is an explicit (integer) operand
of the grouped einsums so that it is laid out / routed together with the tokens.
"""


from autokernel.mesh.ir import CAUSAL, INNER, ROUTED, Graph, Mesh  # noqa: E402


def routing_capacity(idx, M, E, W, margin=0.125, align=64):
    """static rows per (source unit, destination unit) of the routed buffers: the largest pair count any
    unit sends to any unit under block or zigzag token sharding, plus a margin, rounded up"""
    import numpy as np
    a = np.asarray(idx).reshape(M, -1)
    dst = a // (E // W)
    worst = 0
    c = M // (2 * W)
    for i in range(W):
        for rows in (list(range(i * (M // W), (i + 1) * (M // W))),
                     list(range(i * c, (i + 1) * c)) + list(range((2 * W - 1 - i) * c, (2 * W - i) * c))):
            d = dst[rows].reshape(-1)
            for j in range(W):
                worst = max(worst, int((d == j).sum()))
    cap = int(worst * (1 + margin))
    return (cap + align - 1) // align * align


def trace_idx(path, M, domain=0, layer=0):
    """[M, topk] expert ids from the recorded Qwen3-30B-A3B routing trace (concatenating slices if M exceeds one)"""
    import numpy as np
    d = np.load(path, allow_pickle=True)
    a = d["idx"]                                                     # (domains, layers, tokens, topk)
    out = []
    n = 0
    dom, lay = domain, layer
    while n < M:
        out.append(a[dom % a.shape[0], lay % a.shape[1]])
        n += a.shape[2]
        lay += 1
    return np.concatenate(out, 0)[:M].astype("int32")


def build(L=1, M=4096, e=2048, h=32, d=128, f=768, E=128, topk=8, mesh=(("u", 2),), name="w3", idx=None,
          per_layer_routing=False, ends=None):
    """defaults: Qwen3-30B-A3B MoE layer (e 2048, 128 experts x 768, top-8; attention kept MHA 32 x 128).
    idx: optional global routing [M, topk] int tensor (numpy / torch) recorded on the graph (g.meta['idx'])
    so the harness feeds the traced routing and the executor sizes its routed buffers from it."""
    g = Graph(f"{name}_L{L}_M{M}_e{e}_E{E}_k{topk}_f{f}", Mesh(tuple(mesh)))
    W = 1
    for _, n in mesh:
        W *= n
    # per_layer_routing: every layer its own router output (inputs idx_l / wts_l; idx: {l: [M, topk]}), as in a model
    # stack (tools/solve_model.py); else one routing shared by the layers (inputs idx / wts; the single-layer W3)
    g.meta = dict(idx=({f"idx_{l}": v for l, v in idx.items()} if (per_layer_routing and idx is not None) else idx),
                  topk=topk, experts=E, token_axis="s", topk_axis="tk")
    if idx is not None:
        arrs = list(idx.values()) if per_layer_routing else [idx]
        if arrs:                                      # (a 0-layer graph -- a model's head or tail alone -- routes nothing)
            g.meta["cap_rows"] = W * max(routing_capacity(a, M, E, W) for a in arrs)
    g.axis("s", M, flags=(CAUSAL,))
    g.axis("k", M, flags=(CAUSAL,))
    g.axis("e", e)
    g.axis("h", h)
    g.axis("d", d, flags=(INNER,))
    g.axis("hd", 0, parts=("h", "d"))
    g.axis("f", f)
    g.axis("x", E, flags=(ROUTED,))                  # expert axis: routed tiling target
    g.axis("tk", topk)                                # top-k slot axis (tiny, never split)
    from autokernel.workloads.head_tail import stream_in, stream_out
    stream_in(g, "X0", ("s", "e"), ends)
    if not per_layer_routing:
        g.tensor("idx", ("s", "tk"), dtype="int32", role="input")
        g.tensor("wts", ("s", "tk"), role="input")
    x = "X0"
    for l in range(L):
        p = f"_{l}"
        ix, wt = ("idx" + p, "wts" + p) if per_layer_routing else ("idx", "wts")
        if per_layer_routing:
            g.tensor(ix, ("s", "tk"), dtype="int32", role="input")
            g.tensor(wt, ("s", "tk"), role="input")
        g.param("g1" + p, ("e",))
        for q in ("q", "k", "v"):
            g.param("W" + q + p, ("e", "h", "d"))
        g.param("Wo" + p, ("hd", "e"))
        g.param("g2" + p, ("e",))
        g.param("We_up" + p, ("x", "e", "f"))
        g.param("We_gate" + p, ("x", "e", "f"))
        g.param("We_down" + p, ("x", "f", "e"))
        g.tensor("Xn" + p, ("s", "e"))
        g.tensor("rstd1" + p, ("s",), dtype="fp32")
        g.op("norm1" + p, "rowwise", (x, "g1" + p), ("Xn" + p, "rstd1" + p), spec=dict(fn="rmsnorm", reduce_axis="e", stats=("rstd1" + p,)))
        for q in ("q", "k", "v"):
            g.tensor(q.upper() + p, ("s", "h", "d"))
            g.op(q + p, "einsum", ("Xn" + p, "W" + q + p), (q.upper() + p,), contract=("e",))
        g.tensor("O" + p, ("s", "h", "d"))
        g.tensor("L" + p, ("s", "h"), dtype="fp32")
        g.op("attn" + p, "attention", ("Q" + p, "K" + p, "V" + p), ("O" + p, "L" + p), contract=("k",),
             spec=dict(causal=True, merge={"k": "lse"}, rename={"K" + p: {"s": "k"}, "V" + p: {"s": "k"}}, stats=("L" + p,)))
        g.tensor("Y" + p, ("s", "e"))
        g.op("wo" + p, "einsum", ("O" + p, "Wo" + p), ("Y" + p,), contract=("h", "d"))
        g.tensor("X2" + p, ("s", "e"))
        g.op("add1" + p, "elementwise", (x, "Y" + p), ("X2" + p,), spec=dict(fn="add"))
        g.tensor("X2n" + p, ("s", "e"))
        g.tensor("rstd2" + p, ("s",), dtype="fp32")
        g.op("norm2" + p, "rowwise", ("X2" + p, "g2" + p), ("X2n" + p, "rstd2" + p), spec=dict(fn="rmsnorm", reduce_axis="e", stats=("rstd2" + p,)))
        # experts: (token, slot) pairs routed by idx to expert x; the index is an explicit operand
        spec = dict(token_axis="s", expert_axis="x", index=ix, hist="hist", topk_axis="tk")
        g.tensor("H" + p, ("s", "tk", "f"))
        g.tensor("G" + p, ("s", "tk", "f"))
        g.op("eup" + p, "grouped_einsum", ("X2n" + p, "We_up" + p, ix), ("H" + p,), contract=("e",), spec=spec)
        g.op("egate" + p, "grouped_einsum", ("X2n" + p, "We_gate" + p, ix), ("G" + p,), contract=("e",), spec=spec)
        g.tensor("Ha" + p, ("s", "tk", "f"))
        g.op("eact" + p, "elementwise", ("G" + p, "H" + p), ("Ha" + p,), spec=dict(fn="silu_mul"))
        g.tensor("Z" + p, ("s", "tk", "e"))
        g.op("edown" + p, "grouped_einsum", ("Ha" + p, "We_down" + p, ix), ("Z" + p,), contract=("f",), spec=spec)
        g.tensor("Zc" + p, ("s", "e"))
        g.op("combine" + p, "einsum", ("Z" + p, wt), ("Zc" + p,), contract=("tk",))        # weighted sum over slots
        nx = f"X{l + 1}"
        g.tensor(nx, ("s", "e"))
        g.op("add2" + p, "elementwise", ("X2" + p, "Zc" + p), (nx,), spec=dict(fn="add"))
        x = nx
    stream_out(g, x, ends)
    return g


if __name__ == "__main__":
    g = build(L=1)
    for o in g.ops:
        print(f"{o.name:10s} {o.kind:14s} {o.inputs} -> {o.outputs}  iter={o.iter_axes} contract={o.contract_axes}")
