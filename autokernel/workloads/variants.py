"""Tier-2b workloads (paper_notes/EVAL_SPEC.md §4): attention variants under a sequence split -- no library
implementation and no public recipe covers them in the context-parallel / split-KV regime.

  softcap  logit soft-capping (Gemma 2): s = c tanh(s / c), c = 50
  sigmoid  sigmoid attention: O = sum_k sigmoid(s + b) v with b = -log(keys) (no normalizer: the partial over keys is a
           plain sum, so a collective may merge it)
  diff     differential attention (DIFF Transformer): two softmax maps over one value, O = O1 - lambda O2 (two attention
           ops and an elementwise combination; their (O, lse) states merge independently)

  mode prefill  causal self-attention over S tokens, Q / K / V / O zigzag-sharded on the sequence over every mesh dim
                (the C5 setting): head split, ring over the keys, or 2-D combinations are the plan's choice
  mode decode   B requests x one query token per KV head group (GQA 64 / 8 heads x 128) against an N-token cache; the
                caches are resident state whose sharding (heads / requests / positions) is the residency choice, the
                output replicated
"""
import math

from autokernel.mesh.ir import CAUSAL, INNER, ZIGZAG, Graph, Mesh, replicated

SOFTCAP = 50.0
LAMBDA = 0.8                      # DIFF Transformer's lambda_init for deep layers (0.8 - 0.6 exp(-0.3 (l - 1)) -> 0.8)
KINDS = ("softcap", "sigmoid", "diff")


def _spec(kind, causal, n_keys):
    sp = dict(causal=causal, merge={"k": "lse"}, stats=("L",))
    if kind == "softcap":
        sp["softcap"] = SOFTCAP
    elif kind == "sigmoid":
        sp.update(norm="sigmoid", sigmoid_bias=-math.log(n_keys), merge={"k": "sum"}, stats=())
    return sp


def _attn(g, kind, name, q, k, v, o, causal, n_keys, rename=None):
    """one attention op of the variant; returns its output names"""
    sp = _spec(kind, causal, n_keys)
    if rename:
        sp["rename"] = rename
    lead = g.tensors[q].axes
    if kind == "sigmoid":
        g.tensor(o, lead)
        g.op(name, "attention", (q, k, v), (o,), contract=("k",), spec=sp)
        return (o,)
    L = "L" + o[1:] if o.startswith("O") else o + "_L"
    sp["stats"] = (L,)                     # the op's own statistic (diff attention: L1 / L2)
    g.tensor(o, lead)
    g.tensor(L, tuple(a for a in lead if a != "d"), dtype="fp32")
    g.op(name, "attention", (q, k, v), (o, L), contract=("k",), spec=sp)
    return (o, L)


def build(kind, mode="prefill", S=32768, B=1, N=32768, H=32, Hq=64, Hkv=8, D=128, mesh=(("u", 8),)):
    """returns (graph, input layouts, required output layouts)"""
    if kind not in KINDS:
        raise KeyError(kind)
    g = Graph(f"var_{kind}_{mode}_" + (f"S{S}" if mode == "prefill" else f"B{B}_N{N}"), Mesh(tuple(mesh)))
    from autokernel.workloads.single_op import shard_all
    if mode == "prefill":
        g.axis("s", S, flags=(CAUSAL,))
        g.axis("k", S, flags=(CAUSAL,))
        g.axis("h", H)
        g.axis("d", D, flags=(INNER,))
        ren = {}
        qs = ["Q", "Q2"] if kind == "diff" else ["Q"]
        ks = ["K", "K2"] if kind == "diff" else ["K"]
        for t in qs + ks + ["V"]:
            g.tensor(t, ("s", "h", "d"), role="input")
        for t in ks + ["V"]:
            ren[t] = {"s": "k"}
        outs = []
        for j, (q, k) in enumerate(zip(qs, ks)):
            o = "O" if kind != "diff" else f"O{j + 1}"
            _attn(g, kind, f"attn{j + 1}" if kind == "diff" else "attn", q, k, "V", o, True, S,
                  rename={t: m for t, m in ren.items() if t in (k, "V")})
            outs.append(o)
        if kind == "diff":
            g.tensor("O2s", ("s", "h", "d"))
            g.op("lam", "elementwise", ("O2",), ("O2s",), spec=dict(fn="scale", c=LAMBDA))
            g.tensor("O", ("s", "h", "d"))
            g.op("diff", "elementwise", ("O1", "O2s"), ("O",), spec=dict(fn="sub"))
        inl = {t: shard_all(g, t, "s", ZIGZAG) for t in qs + ks + ["V"]}
        fixed = {"O": shard_all(g, "O", "s", ZIGZAG)}
        g.outputs = ["O"]
        return g, inl, fixed
    # decode: query rows s = the Hq / Hkv heads of a KV head's group, head axis h = (kv heads g, requests b) composite
    g.axis("s", Hq // Hkv)
    g.axis("g", Hkv)
    g.axis("b", B)
    g.axis("h", 0, parts=("g", "b"))
    g.axis("k", N)
    g.axis("d", D, flags=(INNER,))
    qs = ["q", "q2"] if kind == "diff" else ["q"]
    ks = ["Kc", "K2c"] if kind == "diff" else ["Kc"]
    for t in qs:
        g.tensor(t, ("s", "h", "d"), role="input")
    for t in ks + ["Vc"]:
        g.param(t, ("h", "k", "d"))
    for j, (q, k) in enumerate(zip(qs, ks)):
        o = "O" if kind != "diff" else f"O{j + 1}"
        _attn(g, kind, f"attn{j + 1}" if kind == "diff" else "attn", q, k, "Vc", o, False, N)
    if kind == "diff":
        g.tensor("O2s", ("s", "h", "d"))
        g.op("lam", "elementwise", ("O2",), ("O2s",), spec=dict(fn="scale", c=LAMBDA))
        g.tensor("O", ("s", "h", "d"))
        g.op("diff", "elementwise", ("O1", "O2s"), ("O",), spec=dict(fn="sub"))
    inl = {t: replicated(g, t) for t in qs}
    fixed = {"O": replicated(g, "O")}
    g.outputs = ["O"]
    return g, inl, fixed
