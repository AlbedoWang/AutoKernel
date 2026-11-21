"""W5: the single-op co-design problems (cases C1 / C2 / C3 / C7) as ir.Graphs with fixed boundary
layouts, so the solver + executor can be compared with the Mercury / Mirage numbers.

  C1 ag_gemm        out[m,n] = X[m,k] W[k,n]          X S(m), W S(n)         -> out S(n)
  C2 gemm_rs        out[m,n] = X[m,k] W[k,n]          X S(k), W S(k)         -> out S(m)
  C3 ar_norm        y = P + R (P partial over devices); o = rmsnorm(y) * G     P partial, R, G R -> y, o R
  C7 ag_norm_linear out = (rmsnorm(X) * G) W           X S(m), G R, W S(n)    -> out S(n)
  C6 vocab_ce       logits = X W (W vocab-sharded); loss[m] = logsumexp_v(logits) - logits[m, labels[m]]
                    X R, W S(v), labels R, vid R (the vocabulary ids, arange: the label pick is
                    sum_v logits[m,v] (labels[m] == vid[v]), so a vocab shard compares against its own ids)  -> loss R
The required output layout is a constraint on the graph output (a transfer is added when the producer's
layout differs).
"""


from autokernel.mesh.ir import BLOCK, CAUSAL, INNER, ZIGZAG, Graph, Layout, Mesh, Tiling, replicated, sharded  # noqa: E402

CASES = {
    "C1": dict(M=(1024, 4096, 16384), K=8192, N=(5120, 14336)),
    "C2": dict(M=(1024, 4096, 16384), K=(4096, 14336), N=8192),
    "C3": dict(M=(1, 8, 32, 128, 512, 2048), H=8192),
    "C4": dict(B=(1, 8), N=(32768, 131072, 524288), Hq=64, Hkv=8, D=128),      # decode GQA attention, TP=2 head-sharded KV
    "W4": dict(B=(1, 8), N=(32768, 131072), Hq=64, Hkv=8, D=128, E=4096, F=16384),  # decode transformer layer (TP=2)
    "C7": dict(M=(1024, 4096, 16384), K=8192, N=(5120, 14336)),
    "C5": dict(S=(16384, 32768, 65536), H=32, D=128),     # context-parallel causal prefill attention (zigzag shards)
    "C6": dict(M=(4096, 16384), E=4096, V=(32000, 128256)),  # vocab-parallel cross-entropy (Megatron); V = global vocab
}


def shapes(case):
    c = CASES[case]
    if case in ("C1", "C7"):
        return [dict(M=m, K=c["K"], N=n) for m in c["M"] for n in c["N"]]
    if case == "C2":
        return [dict(M=m, K=k, N=c["N"]) for m in c["M"] for k in c["K"]]
    if case == "C4":
        return [dict(B=b, D=c["D"], Hkv=c["Hkv"], Hq=c["Hq"], N=n) for b in c["B"] for n in c["N"]]
    if case == "C5":
        return [dict(S=S, H=c["H"], D=c["D"]) for S in c["S"]]
    if case == "C6":
        return [dict(M=m, E=c["E"], V=v) for m in c["M"] for v in c["V"]]
    if case == "W4":
        return [dict(B=b, D=c["D"], E=c["E"], F=c["F"], Hkv=c["Hkv"], Hq=c["Hq"], N=n) for b in c["B"] for n in c["N"]]
    return [dict(M=m, H=c["H"]) for m in c["M"]]


def shard_all(g, t, axis, dist=BLOCK):
    """`axis` of tensor t sharded along every mesh dim (multi-dim shards nest in mesh order): on a 1-D mesh exactly
    sharded(g, t, u, axis); on a 2-D mesh the same total split (world parts), as w1 / llama's sequence shards"""
    if len(g.mesh.dims) == 1:
        return sharded(g, t, g.mesh.names[0], axis, dist)
    from autokernel.mesh.ir import S
    parts = g.axes[axis].parts
    return Layout(t, "mesh", tuple(sorted((u, S(parts[0] if parts else axis, dist)) for u in g.mesh.names)))


def partial_all(g, t, merge="sum"):
    """t partial over every mesh dim (each rank holds one addend of the world-wide sum)"""
    from autokernel.mesh.ir import P
    lay = replicated(g, t)
    for u in g.mesh.names:
        lay = lay.with_state(u, P(merge))
    return lay


def build(case, shape, mesh=(("u", 2),)):
    """returns (graph, input layouts, required output layouts {tensor: Layout}).  The boundary layouts split over
    every mesh dim, so a 2-D mesh solves the same problem as the 1-D mesh of the same world size"""
    g = Graph(f"{case}_" + "_".join(f"{k}{v}" for k, v in shape.items()), Mesh(tuple(mesh)))
    fixed = {}
    if case in ("C1", "C7"):
        g.axis("m", shape["M"])
        g.axis("k", shape["K"])
        g.axis("n", shape["N"] * g.mesh.world)          # N is the per-device slice in the case definition
        g.tensor("X", ("m", "k"), role="input")
        g.param("W", ("k", "n"), resident=shard_all(g, "W", "n"))
        src = "X"
        if case == "C7":
            g.param("G", ("k",))
            g.tensor("Xn", ("m", "k"))
            g.tensor("rstd", ("m",), dtype="fp32")
            g.op("norm", "rowwise", ("X", "G"), ("Xn", "rstd"), spec=dict(fn="rmsnorm", reduce_axis="k", stats=("rstd",)))
            src = "Xn"
        g.tensor("out", ("m", "n"))
        g.op("gemm", "einsum", (src, "W"), ("out",), contract=("k",))
        inl = {"X": shard_all(g, "X", "m")}
        fixed["out"] = shard_all(g, "out", "n")
    elif case == "C2":
        g.axis("m", shape["M"])
        g.axis("k", shape["K"] * g.mesh.world)
        g.axis("n", shape["N"])
        g.tensor("X", ("m", "k"), role="input")
        g.param("W", ("k", "n"), resident=shard_all(g, "W", "k"))
        g.tensor("out", ("m", "n"))
        g.op("gemm", "einsum", ("X", "W"), ("out",), contract=("k",))
        inl = {"X": shard_all(g, "X", "k")}
        fixed["out"] = shard_all(g, "out", "m")
    elif case == "C3":
        g.axis("m", shape["M"])
        g.axis("h", shape["H"])
        g.tensor("P", ("m", "h"), role="input")           # partial over devices
        g.tensor("R", ("m", "h"), role="input")
        g.param("G", ("h",))
        g.tensor("y", ("m", "h"))
        g.op("add", "elementwise", ("P", "R"), ("y",), spec=dict(fn="add"))
        g.tensor("out", ("m", "h"))
        g.tensor("rstd", ("m",), dtype="fp32")
        g.op("norm", "rowwise", ("y", "G"), ("out", "rstd"), spec=dict(fn="rmsnorm", reduce_axis="h", stats=("rstd",)))
        inl = {"P": partial_all(g, "P"), "R": replicated(g, "R")}
        fixed["out"] = replicated(g, "out")
    elif case == "C4":
        # decode: every kv head serves Hq/Hkv query rows (the GQA group is the query axis s), batch folded into
        # the head axis; K/V head-major (per-head contiguous cache).  Inputs head-sharded (TP KV cache), the
        # attention output required replicated (as the baselines all-gather it).
        r_ = shape["Hq"] // shape["Hkv"]
        g.axis("s", r_)
        g.axis("h", shape["B"] * shape["Hkv"])
        g.axis("k", shape["N"])
        g.axis("d", shape["D"], flags=("inner",))
        g.tensor("q", ("s", "h", "d"), role="input")
        g.tensor("K", ("h", "k", "d"), role="input")
        g.tensor("V", ("h", "k", "d"), role="input")
        g.tensor("O", ("s", "h", "d"))
        g.tensor("L", ("s", "h"), dtype="fp32")
        g.op("attn", "attention", ("q", "K", "V"), ("O", "L"), contract=("k",),
             spec=dict(causal=False, merge={"k": "lse"}, stats=("L",)))
        inl = {t: shard_all(g, t, "h") for t in ("q", "K", "V")}
        fixed["O"] = replicated(g, "O")
        g.outputs = ["O"]
        return g, inl, fixed
    elif case == "C6":
        g.axis("m", shape["M"])
        g.axis("e", shape["E"])
        g.axis("v", shape["V"])
        g.tensor("X", ("m", "e"), role="input")
        g.tensor("labels", ("m",), dtype="int32", role="input")
        g.tensor("vid", ("v",), dtype="int32", role="input")
        g.param("W", ("e", "v"), resident=shard_all(g, "W", "v"))
        g.tensor("logits", ("m", "v"))
        g.tensor("L", ("m",), dtype="fp32")
        g.tensor("P", ("m",), dtype="fp32")
        g.tensor("loss", ("m",), dtype="fp32")
        g.op("lmhead", "einsum", ("X", "W"), ("logits",), contract=("e",))
        g.op("lse", "rowwise", ("logits",), ("L",), contract=("v",), spec=dict(fn="logsumexp", reduce_axis="v", merge={"v": "lse"}))
        g.op("pick", "rowwise", ("logits", "labels", "vid"), ("P",), contract=("v",), spec=dict(fn="pick", reduce_axis="v"))
        g.op("ce", "elementwise", ("L", "P"), ("loss",), spec=dict(fn="sub"))
        g.meta = dict(int_init={"vid": "arange", "labels": shape["V"]})
        inl = {"X": replicated(g, "X"), "labels": replicated(g, "labels"), "vid": replicated(g, "vid")}
        fixed["loss"] = replicated(g, "loss")
        g.outputs = ["loss"]
        return g, inl, fixed
    elif case == "C5":
        # causal prefill attention with q / K / V / O zigzag-sharded on the sequence (the Mercury / ring-attention
        # C5 case); key-sharded tilings are excluded by the caller (the context-parallel library leaf needs whole keys)
        g.axis("s", shape["S"], flags=(CAUSAL,))
        g.axis("k", shape["S"], flags=(CAUSAL,))
        g.axis("h", shape["H"])
        g.axis("d", shape["D"], flags=(INNER,))
        for t in ("Q", "K", "V"):
            g.tensor(t, ("s", "h", "d"), role="input")
        g.tensor("O", ("s", "h", "d"))
        g.tensor("L", ("s", "h"), dtype="fp32")
        g.op("attn", "attention", ("Q", "K", "V"), ("O", "L"), contract=("k",),
             spec=dict(causal=True, merge={"k": "lse"}, rename={"K": {"s": "k"}, "V": {"s": "k"}}, stats=("L",)))
        def zz(t):                        # zigzag shards over every dim (nested in mesh order)
            return shard_all(g, t, "s", ZIGZAG)
        inl = {t: zz(t) for t in ("Q", "K", "V")}
        fixed["O"] = zz("O")
        g.outputs = ["O"]
        return g, inl, fixed
    elif case == "W4":
        # one decode step of a pre-norm transformer layer over an existing KV cache (TP=2): norm1 -> q
        # projection -> GQA decode attention (query rows s = Hq/Hkv per kv head; head axis h = (g b) composite,
        # kv-head part leading so it can be sharded) -> Wo -> residual -> norm2 -> gated MLP -> residual.
        # The new token's K/V projection + cache append is not modelled (tiny; identical for every baseline).
        r_, B = shape["Hq"] // shape["Hkv"], shape["B"]
        g.axis("b", B)
        g.axis("e", shape["E"])
        g.axis("g", shape["Hkv"])
        g.axis("s", r_)
        g.axis("d", shape["D"], flags=("inner",))
        g.axis("k", shape["N"])
        g.axis("f", shape["F"])
        g.axis("h", 0, parts=("g", "b"))
        g.tensor("X", ("b", "e"), role="input")
        g.tensor("Kc", ("h", "k", "d"), role="input")
        g.tensor("Vc", ("h", "k", "d"), role="input")
        g.param("g1", ("e",))
        g.param("Wq", ("e", "g", "s", "d"))
        g.param("Wo", ("g", "s", "d", "e"))
        g.param("g2", ("e",))
        g.param("Wup", ("e", "f"))
        g.param("Wgate", ("e", "f"))
        g.param("Wdown", ("f", "e"))
        g.tensor("Xn", ("b", "e"))
        g.tensor("rstd1", ("b",), dtype="fp32")
        g.op("norm1", "rowwise", ("X", "g1"), ("Xn", "rstd1"), spec=dict(fn="rmsnorm", reduce_axis="e", stats=("rstd1",)))
        g.tensor("Q", ("h", "s", "d"))
        g.op("q", "einsum", ("Xn", "Wq"), ("Q",), contract=("e",))
        g.tensor("O", ("h", "s", "d"))
        g.tensor("L", ("h", "s"), dtype="fp32")
        g.op("attn", "attention", ("Q", "Kc", "Vc"), ("O", "L"), contract=("k",),
             spec=dict(causal=False, merge={"k": "lse"}, stats=("L",)))
        g.tensor("Y", ("b", "e"))
        g.op("wo", "einsum", ("O", "Wo"), ("Y",), contract=("g", "s", "d"))
        g.tensor("X2", ("b", "e"))
        g.op("add1", "elementwise", ("X", "Y"), ("X2",), spec=dict(fn="add"))
        g.tensor("X2n", ("b", "e"))
        g.tensor("rstd2", ("b",), dtype="fp32")
        g.op("norm2", "rowwise", ("X2", "g2"), ("X2n", "rstd2"), spec=dict(fn="rmsnorm", reduce_axis="e", stats=("rstd2",)))
        g.tensor("H", ("b", "f"))
        g.op("up", "einsum", ("X2n", "Wup"), ("H",), contract=("e",))
        g.tensor("G", ("b", "f"))
        g.op("gate", "einsum", ("X2n", "Wgate"), ("G",), contract=("e",))
        g.tensor("Ha", ("b", "f"))
        g.op("act", "elementwise", ("G", "H"), ("Ha",), spec=dict(fn="silu_mul"))
        g.tensor("Z", ("b", "e"))
        g.op("down", "einsum", ("Ha", "Wdown"), ("Z",), contract=("f",))
        g.tensor("out", ("b", "e"))
        g.op("add2", "elementwise", ("X2", "Z"), ("out",), spec=dict(fn="add"))
        inl = {"X": replicated(g, "X"), "Kc": shard_all(g, "Kc", "g"), "Vc": shard_all(g, "Vc", "g")}
        fixed["out"] = replicated(g, "out")
    else:
        raise KeyError(case)
    g.outputs = ["out"]
    return g, inl, fixed
