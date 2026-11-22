"""Fixed MLA graphs from 5792dfd5ca086634ac46e5b3fb5b6fe88dcf34d5 for the extraction acceptance test.

MLA decode attention block (DeepSeek-V2-Lite: E 2048, 16 heads, nope 128 + rope 64 query/key dims, value 128, KV
latent rank 512) -- the two graph-level alternatives of (the motivation's MLA case):

  asw  as written: q = norm(x) Wq (heads x 192); the cache holds per-token decompressed K (heads x 192) and V
       (heads x 128); multi-head decode attention; Y = O Wo
  abs  absorbed: W_UK folded into the query projection (q_nope = norm(x) Wqn, heads x 512 in the latent space; q_pe =
       norm(x) Wqr, heads x 64) and W_UV into the output projection (Wov = W_UV Wo, latent 512 -> E); the cache holds the
       latent c (512) and k_pe (64) per token, read once by all heads: one attention whose scores have two parts
       (q_nope . c + q_pe . k_pe) and whose value is the latent c (FlashInfer's / FlashMLA's ckv / kpe form); Y = O Wov

Both compute the same function of the same weights and context (the decompressed cache is c W_UK / c W_UV).  The
caches are resident state (params): their sharding (heads / requests / positions) is the solver's residency choice,
as the motivation's variants asw_{head,batch,seq} / abs_{head,batch,seq} are.  One query token per request: the
attention "query rows" are the heads (abs) or a unit axis (asw); requests are a batch axis.  Residual added.
"""
import math

from autokernel.mesh.ir import INNER, Graph, Mesh

C = dict(E=2048, H=16, DN=128, DR=64, DV=128, KVR=512)
MSCALE = 0.1 * 0.707 * math.log(40.0) + 1.0
SCALE = (C["DN"] + C["DR"]) ** -0.5 * MSCALE * MSCALE


def build(variant, B=32, N=8192, mesh=(("u", 8),)):
    """axis names follow the W4 decode case (price/leaf.py's attention model): h = the attention batch (asw: (heads g,
    requests b) composite, heads leading; abs: the requests), s = query rows (asw: 1; abs: the 16 heads), d = the q.k
    dim, k = cache positions"""
    E, H, DN, DR, DV, KVR = (C[k] for k in ("E", "H", "DN", "DR", "DV", "KVR"))
    g = Graph(f"mla_{variant}_B{B}_N{N}", Mesh(tuple(mesh)))
    g.axis("e", E)
    g.axis("k", N)
    if variant == "asw":
        g.axis("b", B)
        g.axis("g", H)
        g.axis("s", 1)
        g.axis("d", DN + DR, flags=(INNER,))
        g.axis("v", DV, flags=(INNER,))
        g.axis("h", 0, parts=("g", "b"))
        rows = "b"
    else:
        g.axis("h", B)
        g.axis("s", H)                               # the heads are the query rows of one shared latent "KV head"
        g.axis("d", KVR, flags=(INNER,))             # the latent (key nope part and value)
        g.axis("r", DR, flags=(INNER,))              # the rope part of the key
        rows = "h"
    g.tensor("X", (rows, "e"), role="input")
    g.param("g1", ("e",))
    g.tensor("Xn", (rows, "e"))
    g.tensor("rstd", (rows,), dtype="fp32")
    g.op("norm", "rowwise", ("X", "g1"), ("Xn", "rstd"), spec=dict(fn="rmsnorm", reduce_axis="e", stats=("rstd",)))
    if variant == "asw":
        g.param("Wq", ("e", "g", "s", "d"))
        g.param("Kc", ("h", "k", "d"))
        g.param("Vc", ("h", "k", "v"))
        g.param("Wo", ("g", "s", "v", "e"))
        g.tensor("Q", ("h", "s", "d"))
        g.op("q", "einsum", ("Xn", "Wq"), ("Q",), contract=("e",))
        g.tensor("O", ("h", "s", "v"))
        g.tensor("L", ("h", "s"), dtype="fp32")
        g.op("attn", "attention", ("Q", "Kc", "Vc"), ("O", "L"), contract=("k",),
             spec=dict(causal=False, merge={"k": "lse"}, stats=("L",), scale=SCALE))
        g.tensor("Y", (rows, "e"))
        g.op("wo", "einsum", ("O", "Wo"), ("Y",), contract=("g", "s", "v"))
    elif variant == "abs":
        g.param("Wqn", ("e", "s", "d"))
        g.param("Wqr", ("e", "s", "r"))
        g.param("Cn", ("h", "k", "d"))
        g.param("Cr", ("h", "k", "r"))
        g.param("Wov", ("s", "d", "e"))
        g.tensor("Qn", ("h", "s", "d"))
        g.op("qn", "einsum", ("Xn", "Wqn"), ("Qn",), contract=("e",))
        g.tensor("Qr", ("h", "s", "r"))
        g.op("qr", "einsum", ("Xn", "Wqr"), ("Qr",), contract=("e",))
        g.tensor("O", ("h", "s", "d"))
        g.tensor("L", ("h", "s"), dtype="fp32")
        g.op("attn", "attention", ("Qn", "Cn", "Cn", "Qr", "Cr"), ("O", "L"), contract=("k",),
             spec=dict(causal=False, merge={"k": "lse"}, stats=("L",), scale=SCALE, score_parts=((3, 4),)))
        g.tensor("Y", (rows, "e"))
        g.op("wo", "einsum", ("O", "Wov"), ("Y",), contract=("s", "d"))
    else:
        raise KeyError(variant)
    g.tensor("out", (rows, "e"))
    g.op("add", "elementwise", ("X", "Y"), ("out",), spec=dict(fn="add"))
    g.outputs = ["out"]
    return g


ALTERNATIVES = ("asw", "abs")
