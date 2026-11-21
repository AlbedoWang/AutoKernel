"""Graph-level alternatives.  The MLA decode block as written and with the weight absorption
(workloads/mla.py) compute the same function: from one set of latent weights (W_q nope / rope parts, W_UK, W_UV, W_o)
and one latent cache (c, k_pe), the as-written graph gets Wq = [Wq_nope, Wq_pe], K = [c W_UK, k_pe], V = c W_UV, and
the absorbed graph (two-part scores, value = the latent) Wqn = Wq_nope W_UK^T, Wqr = Wq_pe, caches c and k_pe,
W_ov = W_UV W_o; both graphs' fp64 references (mesh/sim.py) agree.  search/alts.choose returns the alternative of least objective."""
import numpy as np

from autokernel.mesh.sim import reference
from autokernel.search.alts import Alt, choose
from autokernel.workloads import mla


def _small(monkeypatch):
    monkeypatch.setattr(mla, "C", dict(E=32, H=4, DN=8, DR=4, DV=8, KVR=16))
    monkeypatch.setattr(mla, "SCALE", 0.2)


def test_absorbed_equals_as_written(monkeypatch):
    _small(monkeypatch)
    E, H, DN, DR, DV, R = 32, 4, 8, 4, 8, 16
    B, N = 3, 10
    rng = np.random.default_rng(0)
    x, g1 = rng.standard_normal((B, E)), 1 + 0.1 * rng.standard_normal(E)
    wqn, wqp = rng.standard_normal((E, H, DN)) / 4, rng.standard_normal((E, H, DR)) / 4
    wuk, wuv = rng.standard_normal((R, H, DN)) / 4, rng.standard_normal((R, H, DV)) / 4
    wo = rng.standard_normal((H, DV, E)) / 4
    c, kpe = rng.standard_normal((B, N, R)), rng.standard_normal((B, N, DR))
    # as written (h = (g heads, b requests), s = 1)
    ga = mla.build("asw", B=B, N=N, mesh=(("u", 1),))
    Wq = np.concatenate([wqn, wqp], -1)[:, :, None, :]                                    # e g s d
    K = np.concatenate([np.einsum("bnr,rhd->hbnd", c, wuk), np.broadcast_to(kpe[None], (H, B, N, DR))], -1)
    V = np.einsum("bnr,rhv->hbnv", c, wuv)
    va = reference(ga, {"X": x, "g1": g1, "Wq": Wq, "Kc": K.reshape(H * B, N, DN + DR), "Vc": V.reshape(H * B, N, DV),
                        "Wo": wo[:, None]})
    # absorbed (h = requests, s = heads): scores q_nope . c + q_pe . k_pe, value c, output in the latent space
    gb = mla.build("abs", B=B, N=N, mesh=(("u", 1),))
    Wqn = np.einsum("ehn,rhn->ehr", wqn, wuk)                                             # e s d
    Wov = np.einsum("rhv,hve->hre", wuv, wo)                                              # s d e
    vb = reference(gb, {"X": x, "g1": g1, "Wqn": Wqn, "Wqr": wqp, "Cn": c, "Cr": kpe, "Wov": Wov})
    assert np.abs(va["out"] - vb["out"]).max() <= 1e-9 * np.abs(va["out"]).max()


def test_choose_least_objective():
    regs = {"attn": [Alt("attn", "asw"), Alt("attn", "abs")]}
    choice, payload, rows = choose(regs, lambda ch: ({"asw": 143.0, "abs": 74.0}[ch["attn"].name], ch["attn"].name))
    assert choice["attn"].name == "abs" and payload == "abs" and len(rows) == 2
