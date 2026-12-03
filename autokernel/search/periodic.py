"""Name maps that compose a whole model's graph from its traced parts (workloads/llama_torch.py): the head, one
layer repeated L times, the tail.  The parts meet through the residual stream the tracer names X0 (a layer's input) /
X1 (its output); a layer's own names carry the token '_0'."""
from __future__ import annotations


def layer_rename(L, l, suffix="_0", stream=("X0", "X1")):
    """name map of the one-layer graph's plan into layer l of an L-layer graph: every layer token '_0' (followed by '_'
    or the end: 'ddown_0_Ha_0' -> 'ddown_l_Ha_l') -> '_l'; the stream X0 / X1 -> X{l} / X{l+1}; in a training graph the
    gradient stream too: the one layer's upstream gradient dX1 -> dX{l+1}_acc (the last layer: the model's dX{L}), its
    accumulated input gradient dX0_acc -> dX{l}_acc (and the accumulating op acc_X0 -> acc_X{l})"""
    import re
    tok = re.compile(re.escape(suffix) + r"(?=_|$)")
    xtok = re.compile(r"(?<=_)" + re.escape(stream[0]) + r"(?=_|$)")
    special = {stream[0]: f"X{l}", stream[1]: f"X{l + 1}", "dX1": f"dX{L}" if l == L - 1 else f"dX{l + 1}_acc",
               "dX0_acc": f"dX{l}_acc", "dX0": f"dX{l}", "acc_X0": f"acc_X{l}"}

    def ren(name):
        if not isinstance(name, str):
            return name
        if name.endswith("#rc"):
            return ren(name[:-3]) + "#rc"
        if name in special:
            return special[name]
        # op names that embed the stream tensor (dnorm1_0_X0: the norm's input-gradient op) follow it to X{l}
        return xtok.sub(f"X{l}", tok.sub(f"_{l}", name))
    return ren


def end_rename(L, end):
    """name map of the head's / tail's plan (solved on the 0-layer graph with that end) into the L-layer model: the head
    writes X0 and, in a training step, reads the stream's accumulated gradient dX0 -> dX0_acc; the tail reads X0 ->
    X{L} and writes its gradient dX0 -> dX{L} (op names that embed the stream follow it)"""
    import re
    if end == "head":
        special = {"dX0": "dX0_acc"}
        return lambda n: special.get(n, n) if isinstance(n, str) else n
    xtok = re.compile(r"(?<=_)X0(?=_|$)")
    special = {"X0": f"X{L}", "dX0": f"dX{L}"}

    def ren(n):
        if not isinstance(n, str):
            return n
        if n.endswith("#rc"):
            return ren(n[:-3]) + "#rc"
        return special[n] if n in special else xtok.sub(f"X{L}", n)
    return ren
