"""The two ends of a whole model (PLAN_next M6 8.1): the embedding lookup that produces the residual stream's first
tensor X0, and the final norm + lm_head (+ the cross-entropy of a training step) that consume its last.

Both are ordinary graph ops, tiled, priced and merged like any other:
  embed   X0[t, e] = sum_voc Emb[voc, e] (tok[t] == vid[voc])     (rowwise fn embed, executed as a row gather)
          a vocabulary-sharded table leaves a partial sum over voc (Megatron's vocab-parallel embedding) by the same
          derivation as a contraction; its gradient is the scatter-add dEmb = sum_t dX0[t, e] (tok[t] == vid[voc])
  normf   Xf = rmsnorm(X_L) gf
  lmhead  logits = Xf Wout
  (train) loss[t] = logsumexp_voc(logits) - logits[t, labels[t]]   (single_op C6: vocab-parallel cross-entropy)
The token axes are the stream's leading axes, the model dim its last.  Integer inputs: tok and labels random ids,
vid = arange (the vocabulary ids: a vocab shard compares against its own)."""
from __future__ import annotations

VOCAB = dict(llama3=128256, dsv2lite=102400, qwen3moe=151936)
VAXIS = "voc"


def _int_init(g, **kw):
    meta = getattr(g, "meta", None) or {}
    meta.setdefault("int_init", {}).update(kw)
    g.meta = meta


def head(g, x0, axes, vocab):
    """declare the stream's first tensor x0 (axes: token axes + the model dim) as the embedding of the token ids tok"""
    if VAXIS not in g.axes:
        g.axis(VAXIS, vocab)
    tok_axes, e = tuple(axes[:-1]), axes[-1]
    g.tensor("tok", tok_axes, dtype="int32", role="input")
    if "vid" not in g.tensors:
        g.tensor("vid", (VAXIS,), dtype="int32", role="input")
    g.param("Emb", (VAXIS, e))
    g.tensor(x0, tuple(axes))
    g.op("embed", "rowwise", ("Emb", "tok", "vid"), (x0,), contract=(VAXIS,), spec=dict(fn="embed", reduce_axis=VAXIS))
    _int_init(g, tok=vocab, vid="arange")


def tail(g, x, vocab, loss=False):
    """the final norm and lm_head on the stream's last tensor x (+ the cross-entropy with loss); sets g.outputs"""
    if VAXIS not in g.axes:
        g.axis(VAXIS, vocab)
    axes = g.tensors[x].axes
    tok_axes, e = tuple(axes[:-1]), axes[-1]
    g.param("gf", (e,))
    g.tensor("Xf", axes)
    g.tensor("rstdf", tok_axes, dtype="fp32")
    g.op("normf", "rowwise", (x, "gf"), ("Xf", "rstdf"), spec=dict(fn="rmsnorm", reduce_axis=e, stats=("rstdf",)))
    g.param("Wout", (e, VAXIS))
    g.tensor("logits", tok_axes + (VAXIS,))
    g.op("lmhead", "einsum", ("Xf", "Wout"), ("logits",), contract=(e,))
    if not loss:
        g.outputs = ["logits"]
        return
    if "vid" not in g.tensors:
        g.tensor("vid", (VAXIS,), dtype="int32", role="input")
    g.tensor("labels", tok_axes, dtype="int32", role="input")
    for t in ("Lse", "Pk", "loss"):
        g.tensor(t, tok_axes, dtype="fp32")
    g.op("lse", "rowwise", ("logits",), ("Lse",), contract=(VAXIS,),
         spec=dict(fn="logsumexp", reduce_axis=VAXIS, merge={VAXIS: "lse"}))
    g.op("pick", "rowwise", ("logits", "labels", "vid"), ("Pk",), contract=(VAXIS,), spec=dict(fn="pick", reduce_axis=VAXIS))
    g.op("ce", "elementwise", ("Lse", "Pk"), ("loss",), spec=dict(fn="sub"))
    g.outputs = ["loss"]
    _int_init(g, labels=vocab, vid="arange")


def stream_in(g, x0, axes, ends):
    """the builders' first stream tensor: the embedding of the token ids (ends: head) or a graph input"""
    if ends and ends.get("head"):
        head(g, x0, axes, ends["vocab"])
    else:
        g.tensor(x0, tuple(axes), role="input")


def stream_out(g, x, ends):
    """the builders' last stream tensor: consumed by the tail (ends: tail = 'logits' | 'loss') or the graph output"""
    if ends and ends.get("tail"):
        tail(g, x, ends["vocab"], loss=ends["tail"] == "loss")
    else:
        g.outputs = [x]
