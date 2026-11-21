"""An lse-coupled partial merged inside its consumer (search/caps 'rfold', kernel/lower_ops._peer_fold): the window's
kernel graph reads every rank's copy of the attention output and of its statistic through a peer axis, and its value
equals the consumer applied to the log-sum-exp merge of the copies; the search offers the window with the statistic as
an extra boundary input."""
import os

import numpy as np

os.environ.setdefault("AK_MACHINE", "h100x8")

from autokernel.kernel.lower_ops import PEER_AXIS, lower  # noqa: E402
from autokernel.kernel.refeval import result  # noqa: E402
from autokernel.mesh import candidates as C  # noqa: E402
from autokernel.mesh.ir import Tiling  # noqa: E402
from autokernel.workloads.models import llama_decode  # noqa: E402


def _graph(W=4):
    return llama_decode(L=1, B=2, N=64, e=16, h=4, kv=2, d=8, f=32, mesh=(("u", W),))


def test_peer_fold_expression_equals_lse_merge():
    W = 4
    g = _graph(W)
    wo = g.op_by_name("wo_0")
    t_wo = Tiling("mesh", "wo_0", ())
    kg = lower(g, ["wo_0"], {"wo_0": t_wo}, boundary_modes={"O_0": "rfold:L_0"})
    assert kg.inputs["O_0"].axes[0] == PEER_AXIS and kg.inputs["L_0"].axes[0] == PEER_AXIS
    assert kg.axes[PEER_AXIS] == W
    rng = np.random.default_rng(0)
    small = dict(kg.axes)
    env = {n: rng.standard_normal(tuple(small[a] for a in bt.axes)) for n, bt in kg.inputs.items()}
    O, L = env["O_0"], env["L_0"]                       # leaf axes (p, g, b, s, d) and (p, g, b, s)
    assert kg.inputs["O_0"].axes[1:] == ("g", "b", "s", "d") and kg.inputs["L_0"].axes[1:] == ("g", "b", "s")
    M = L.max(0, keepdims=True)
    w = np.exp(L - M)
    merged = (w[..., None] * O).sum(0) / w.sum(0)[..., None]
    out = wo.outputs[0]
    got = np.asarray(result(kg.outputs[out], env, list(kg.order), sizes=small))
    wo_ax = "".join({"g": "g", "s": "s", "d": "d", "e": "e"}[a] for a in kg.inputs["Wo_0"].axes)
    want = np.einsum(f"gbsd,{wo_ax}->be", merged, env["Wo_0"])
    present = [a for a in kg.order if a in ("b", "e")]
    assert np.allclose(np.transpose(got.reshape([small[a] for a in present]), [present.index(a) for a in ("b", "e")]),
                       want, rtol=1e-9, atol=1e-9)


def test_search_offers_the_folded_window():
    """with the attention split over its keys, the window {wo} has an rfold candidate reading O and its statistic"""
    from autokernel.mesh.ir import replicated
    from autokernel.search.boundary import Sources, boundary_specs, joint_tilings, windows
    from autokernel.price import machine as PM
    m, _ = PM.load("h100x8")
    g = _graph(8)
    attn = g.op_by_name("attn_0")
    k_split = [t for t in C.tilings(g, attn) if any(a == "k" for _, a, _ in t.map) and not t.mesh_serial]
    assert k_split
    src = Sources(g, {"X0": replicated(g, "X0")}, lambda op, t: op.name != "attn_0" or t in k_split)
    w = next(w for w in windows(g) if w.ops == ("wo_0",))
    found = []
    for tl in joint_tilings(g, w):
        for k in boundary_specs(g, m, w, tl, src):
            if any(str(v).startswith("rfold:") for v in k.modes.values()):
                found.append(k)
    assert found
    k = found[0]
    assert k.modes["O_0"] == "rfold:L_0" and "L_0" in k.ins
    assert all(st.kind == "P" and st.merge == "lse" for _, st in k.ins["L_0"].per_unit)
    # the mechanism switch (Space.caps_off / tools/solve.py --off rfold): the row is gone, nothing else changes
    for tl in joint_tilings(g, w):
        on = [k for k in boundary_specs(g, m, w, tl, src) if not any(str(v).startswith("rfold:") for v in k.modes.values())]
        off = boundary_specs(g, m, w, tl, src, caps_off=("rfold",))
        assert [k.key() if hasattr(k, "key") else repr(k) for k in off] == [k.key() if hasattr(k, "key") else repr(k) for k in on]
