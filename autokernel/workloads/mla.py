"""One MLA specification: latent KV state, decompression weights, direct-sum keys and attention."""
import math

from autokernel.mesh.ir import INNER, Graph, Mesh

C = dict(E=2048, H=16, DN=128, DR=64, DV=128, KVR=512)
MSCALE = 0.1 * 0.707 * math.log(40.0) + 1.0
SCALE = (C["DN"] + C["DR"]) ** -0.5 * MSCALE * MSCALE


def _axes(g, B, N, E, H, DN, DR, DV, KVR):
    for name, size in (("b", B), ("g", H), ("s", 1), ("k", N), ("e", E)):
        g.axis(name, size)
    for name, size in (("dn", DN), ("dr", DR), ("v", DV), ("r", KVR)):
        g.axis(name, size, flags=(INNER,))
    g.axis("d", 0, sum_of=("dn", "dr"))
    g.axis("h", 0, parts=("g", "b"))


def _attention(g, x, suffix="", scale=SCALE):
    p = suffix
    for name, axes in (("Wq", ("e", "g", "s", "d")), ("W_UK", ("g", "r", "dn")),
                       ("W_UV", ("g", "r", "v")), ("Wo", ("g", "s", "v", "e"))):
        g.param(name + p, axes)
    g.tensor("C" + p, ("b", "k", "r"), role="state")
    g.tensor("Kr" + p, ("b", "k", "dr"), role="state")
    g.tensor("Kn" + p, ("h", "k", "dn"))
    g.op("uk" + p, "einsum", ("C" + p, "W_UK" + p), ("Kn" + p,), contract=("r",))
    g.tensor("Kc" + p, ("h", "k", "d"))
    g.op("key" + p, "elementwise", ("Kn" + p, "Kr" + p), ("Kc" + p,), spec=dict(fn="concat", axis="d"))
    g.tensor("Vc" + p, ("h", "k", "v"))
    g.op("uv" + p, "einsum", ("C" + p, "W_UV" + p), ("Vc" + p,), contract=("r",))
    g.tensor("Q" + p, ("h", "s", "d"))
    g.op("q" + p, "einsum", (x, "Wq" + p), ("Q" + p,), contract=("e",))
    g.tensor("O" + p, ("h", "s", "v"))
    g.tensor("L" + p, ("h", "s"), dtype="fp32")
    g.op("attn" + p, "attention", ("Q" + p, "Kc" + p, "Vc" + p), ("O" + p, "L" + p), contract=("k",),
         spec=dict(causal=False, merge={"k": "lse"}, stats=("L" + p,), scale=scale))
    g.tensor("Y" + p, ("b", "e"))
    g.op("wo" + p, "einsum", ("O" + p, "Wo" + p), ("Y" + p,), contract=("g", "s", "v"))
    return "Y" + p


def build(B=32, N=8192, mesh=(("u", 8),)):
    g = Graph(f"mla_B{B}_N{N}", Mesh(tuple(mesh)))
    _axes(g, B, N, **C)
    g.tensor("X", ("b", "e"), role="input")
    g.param("g1", ("e",))
    g.tensor("Xn", ("b", "e"))
    g.tensor("rstd", ("b",), dtype="fp32")
    g.op("norm", "rowwise", ("X", "g1"), ("Xn", "rstd"), spec=dict(fn="rmsnorm", reduce_axis="e", stats=("rstd",)))
    y = _attention(g, "Xn")
    g.tensor("out", ("b", "e"))
    g.op("add", "elementwise", ("X", y), ("out",), spec=dict(fn="add"))
    g.outputs = ["out"]
    return g
