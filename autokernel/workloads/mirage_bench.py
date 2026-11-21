"""Mirage's six benchmarks (mirage/benchmark/*.py) as one-GPU mesh graphs at Mirage's own shapes (our search's
plan for each next to Mirage's best µGraph).  Same functions as the benchmarks: no 1/sqrt(d) scale and no max shift in
the attention (our attention op keeps the stable max shift: equal in R); Mirage's rms_norm has no gain and no epsilon
(ours: a gain of ones, epsilon 1e-6 -- immaterial at these magnitudes).  nTrans's alpha * A is an einsum with no
contraction (a Hadamard product).

  rmsnorm     O = rms_norm(X) W                         X (2bs, 4096), W (4096, 6144)
  gated_mlp   O = silu(X W1) * (X W2)                   X (8, 4096), W1, W2 (4096, 4096)
  lora        O = X W + (X A) B                         X (16, 256), W (256, 4096), A (256, 16), B (16, 4096)
  gqa         O = softmax(Q K) V                        Q (2bs, 256, 64), K^T (2bs, 64, 4096), V (2bs, 4096, 64)
  qknorm_gqa  O = softmax(rms(Q) K) rms(V)              as gqa
  ntrans      O = rms(X + alpha * (rms(H) + X))         H, X, alpha (8bs, 4096)
"""
from autokernel.mesh.ir import INNER, Graph, Mesh

NAMES = ("rmsnorm", "gated_mlp", "lora", "gqa", "qknorm_gqa", "ntrans")


def _norm(g, name, x, axis, rows):
    g.param(f"g_{name}", (axis,))
    g.tensor(f"{name}_out", rows + (axis,))
    g.tensor(f"{name}_rstd", rows, dtype="fp32")
    g.op(name, "rowwise", (x, f"g_{name}"), (f"{name}_out", f"{name}_rstd"),
         spec=dict(fn="rmsnorm", reduce_axis=axis, stats=(f"{name}_rstd",)))
    return f"{name}_out"


def build(name, bs=1, mesh=(("u", 1),)):
    g = Graph(f"mirage_{name}_bs{bs}", Mesh(tuple(mesh)))
    if name == "rmsnorm":
        g.axis("m", 2 * bs), g.axis("e", 4096), g.axis("n", 6144)
        g.tensor("X", ("m", "e"), role="input")
        g.param("W", ("e", "n"))
        xn = _norm(g, "norm", "X", "e", ("m",))
        g.tensor("O", ("m", "n"))
        g.op("mm", "einsum", (xn, "W"), ("O",), contract=("e",))
    elif name == "gated_mlp":
        g.axis("m", 8), g.axis("e", 4096), g.axis("f", 4096)
        g.tensor("X", ("m", "e"), role="input")
        g.param("W1", ("e", "f"))
        g.param("W2", ("e", "f"))
        g.tensor("A", ("m", "f"))
        g.tensor("Bv", ("m", "f"))
        g.op("mm1", "einsum", ("X", "W1"), ("A",), contract=("e",))
        g.op("mm2", "einsum", ("X", "W2"), ("Bv",), contract=("e",))
        g.tensor("O", ("m", "f"))
        g.op("act", "elementwise", ("A", "Bv"), ("O",), spec=dict(fn="silu_mul"))
    elif name == "lora":
        g.axis("m", 16), g.axis("e", 256), g.axis("n", 4096), g.axis("r", 16)
        g.tensor("X", ("m", "e"), role="input")
        g.param("W", ("e", "n"))
        g.param("A", ("e", "r"))
        g.param("B", ("r", "n"))
        g.tensor("C", ("m", "n"))
        g.tensor("D", ("m", "r"))
        g.tensor("E", ("m", "n"))
        g.op("xw", "einsum", ("X", "W"), ("C",), contract=("e",))
        g.op("xa", "einsum", ("X", "A"), ("D",), contract=("e",))
        g.op("db", "einsum", ("D", "B"), ("E",), contract=("r",))
        g.tensor("O", ("m", "n"))
        g.op("add", "elementwise", ("C", "E"), ("O",), spec=dict(fn="add"))
    elif name in ("gqa", "qknorm_gqa"):
        g.axis("h", 2 * bs), g.axis("s", 256), g.axis("k", 4096), g.axis("d", 64, flags=(INNER,))
        g.tensor("Q", ("h", "s", "d"), role="input")
        g.tensor("K", ("h", "k", "d"), role="input")
        g.tensor("V", ("h", "k", "d"), role="input")
        q, v = "Q", "V"
        if name == "qknorm_gqa":
            q = _norm(g, "qn", "Q", "d", ("h", "s"))
            v = _norm(g, "vn", "V", "d", ("h", "k"))
        g.tensor("O", ("h", "s", "d"))
        g.tensor("L", ("h", "s"), dtype="fp32")
        g.op("attn", "attention", (q, "K", v), ("O", "L"), contract=("k",),
             spec=dict(causal=False, merge={"k": "lse"}, stats=("L",), scale=1.0))
    elif name == "ntrans":
        g.axis("m", 8 * bs), g.axis("e", 4096)
        for t in ("H", "X", "alpha"):
            g.tensor(t, ("m", "e"), role="input")
        hn = _norm(g, "nh", "H", "e", ("m",))
        g.tensor("A", ("m", "e"))
        g.op("add1", "elementwise", (hn, "X"), ("A",), spec=dict(fn="add"))
        g.tensor("Bm", ("m", "e"))
        g.op("mul", "einsum", ("alpha", "A"), ("Bm",), contract=())
        g.tensor("C", ("m", "e"))
        g.op("add2", "elementwise", ("X", "Bm"), ("C",), spec=dict(fn="add"))
        o = _norm(g, "no", "C", "e", ("m",))
        g.tensor("O", ("m", "e"))
        g.op("copy", "elementwise", (o,), ("O",), spec=dict(fn="copy"))
    else:
        raise KeyError(name)
    g.outputs = ["O"]
    return g
