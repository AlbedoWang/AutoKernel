"""The GPU-side code paths that run on a CPU: the library runner's exact attention for every variant (the fallback that
executes what no library implements, and the reference), the softmax scale on the library paths, the implementation
dispatch shared by pricing and execution, and the source the generators emit for NVLink multicast and the peer-axis fold.
(Kernels are compiled and run only on the GPU machine.)"""
import math
import os

import numpy as np
import pytest

os.environ.setdefault("AK_MACHINE", "h100x8")

torch = pytest.importorskip("torch")


def _np_attn(q, k, v, scale, causal=False, cap=None, norm="softmax", bias=0.0, parts=(), q_pos=None):
    """q [B,H,S,D], k / v [B,H,K,D]; parts [(q_j, k_j)]"""
    s = np.einsum("bhsd,bhkd->bhsk", q, k)
    for qj, kj in parts:
        s = s + np.einsum("bhsd,bhkd->bhsk", qj, kj)
    s = s * scale
    if cap:
        s = cap * np.tanh(s / cap)
    S, K = s.shape[-2:]
    if causal:
        qp = np.arange(K - S, K) if q_pos is None else np.asarray(q_pos)
        s = np.where(np.arange(K)[None, :] <= qp[:, None], s, -np.inf)
    if norm == "sigmoid":
        return np.einsum("bhsk,bhkd->bhsd", 1.0 / (1.0 + np.exp(-(s + bias))), v), None
    m = s.max(-1, keepdims=True)
    p = np.exp(s - m)
    l = p.sum(-1, keepdims=True)
    return np.einsum("bhsk,bhkd->bhsd", p, v) / l, (m + np.log(l))


@pytest.mark.parametrize("case", ["softmax", "causal", "softcap", "sigmoid", "parts", "cp_rows"])
def test_attention_chunked_equals_definition(case):
    from autokernel.runtime.lib import attention_chunked
    rng = np.random.default_rng(1)
    B, H, S, K, D = 1, 2, 8, 24, 16
    q, k, v = (rng.standard_normal(sh) for sh in ((B, H, S, D), (B, H, K, D), (B, H, K, D)))
    kw, nkw = {}, {}
    causal = case in ("causal", "softcap", "cp_rows")
    if case == "softcap":
        kw["cap"] = nkw["cap"] = 0.7
    if case == "sigmoid":
        kw.update(norm="sigmoid", bias=-math.log(K))
        nkw.update(norm="sigmoid", bias=-math.log(K))
    parts = ()
    if case == "parts":
        parts = ((rng.standard_normal((B, H, S, 4)), rng.standard_normal((B, H, K, 4))),)
    q_pos = None
    if case == "cp_rows":                                # this unit's query rows of a zigzag shard: global positions
        q_pos = np.concatenate([np.arange(2, 6), np.arange(16, 20)])
    scale = 0.31
    o, lse = attention_chunked(*(torch.tensor(x) for x in (q, k, v)), causal, scale, parts=tuple((torch.tensor(a), torch.tensor(b)) for a, b in parts),
                               q_pos=None if q_pos is None else torch.tensor(q_pos), chunk=7, **kw)
    want, wl = _np_attn(q, k, v, scale, causal, parts=parts, q_pos=q_pos, **nkw)
    assert np.allclose(o.numpy(), want, atol=1e-10)
    if wl is None:
        assert lse is None
    else:
        assert np.allclose(lse.numpy(), wl, atol=1e-10)


def test_library_softmax_paths_use_the_op_scale():
    """fp32 library attention (reference / checks) with a spec scale: the scale is applied (it used to be ignored)"""
    from types import SimpleNamespace
    from autokernel.runtime.lib import attention_fwd4
    rng = np.random.default_rng(2)
    q, k, v = (torch.tensor(rng.standard_normal((1, 2, 4, 8))) for _ in range(3))
    op = SimpleNamespace(spec=dict(scale=0.05), kind="attention")
    o, lse = attention_fwd4(op, q, k, v, False, "cudnn")
    want, wl = _np_attn(q.numpy(), k.numpy(), v.numpy(), 0.05)
    assert np.allclose(o.numpy(), want, atol=1e-10) and np.allclose(lse.numpy(), wl, atol=1e-10)


def test_dispatch_is_shared_and_variant_aware(monkeypatch):
    from autokernel.mesh import candidates as C
    from autokernel.runtime.dispatch import dispatch, leaf_dispatch
    from autokernel.workloads.registry import workload
    from tests.helpers.mla_manual import build as manual_mla     # the absorbed form as a graph (MLA is written once)
    g = manual_mla("abs", B=32, N=8192, mesh=(("u", 8),))
    op = g.op_by_name("attn")
    t = next(t for t in C.tilings(g, op) if any(a == "h" for _, a, _ in t.map))
    assert leaf_dispatch(g, op, t) == "flashinfer_mla"           # h100x8 libs include flashinfer; 512 + 64 fits
    assert dispatch(g, op, 16, 8192, machine="h200x2") == "sdpa_math_parts"     # no flashinfer installed there
    for kind, want in (("softcap", "fa3_softcap"), ("sigmoid", "torch_chunked")):
        gv, _ = workload(dict(kind="variant", variant=kind, mode="prefill", S=4096, mesh=[8]))
        assert dispatch(gv, gv.op_by_name("attn")) == want
    gd, _ = workload(dict(kind="single", case="C4", shape=dict(B=1, D=128, Hkv=8, Hq=64, N=32768), mesh=[8]))
    monkeypatch.setenv("AK_LIB_ONLY", "1")                 # the package default: library kernels only
    assert dispatch(gd, gd.op_by_name("attn"), 8, 32768) == "cudnn"
    monkeypatch.setenv("AK_LIB_ONLY", "0")                 # templates allowed: the split-KV decode template
    assert dispatch(gd, gd.op_by_name("attn"), 8, 32768) == "triton_decode"


def _c3_window_kg(mesh=(("u", 8),), modes=None):
    from autokernel.kernel.lower_ops import lower
    from autokernel.mesh.ir import Tiling
    from autokernel.workloads import single_op as SO
    g, _, _ = SO.build("C3", dict(M=2048, H=8192), mesh=mesh)
    t = {"add": Tiling("mesh", "add", (("u", "m", __import__("autokernel.mesh.ir", fromlist=["BLOCK"]).BLOCK),)),
         "norm": Tiling("mesh", "norm", (("u", "m", __import__("autokernel.mesh.ir", fromlist=["BLOCK"]).BLOCK),))}
    return g, lower(g, ["add", "norm"], t, boundary_modes=modes or {})


def test_ew_multicast_source():
    """the fused add + RMSNorm with a multicast reduce-load of its own rows (mcrs) and a multicast store of its output
    (mcst): multimem instructions in the source; without the modes, none (the kernel's source is unchanged)"""
    from autokernel.codegen.skeletons.ew import ew_spec, source
    from autokernel.kernel.lower_ops import out_axes
    g, kg = _c3_window_kg(modes={"P": "mcrs", "out": "mcst"})
    outs = list(kg.outputs) + list(kg.stats)
    sp = ew_spec(kg, {n: out_axes(g, kg, n) for n in outs}, mc=["P"], mcst=["out"], world=8)
    src, _ = source(kg, sp, "k")
    # the multimem PTX is printed once, in the shared runtime header the kernels call (codegen/rt/ak_rt.cuh)
    assert "ak::multimem_load_bf16x8" in src and "ak::multimem_store16" in src and "ak_mc_ld8" in src
    from pathlib import Path
    import autokernel.codegen as CG
    rt = (Path(CG.__file__).parent / "rt" / "ak_rt.cuh").read_text()
    assert "multimem.ld_reduce" in rt and "multimem.st" in rt
    # every read of the multicast input goes through the reduce-load (the register-resident row preload too: a plain
    # load through the multicast address would read one rank's copy -- found on the GPU, rel 0.65)
    import re
    pidx = dict(re.findall(r"(\w+)@(\d+)", src.split("// tensors:")[1].split("\n")[0]))
    reads = [ln for ln in src.split("\n") if f"p[{pidx['P']}]" in ln]
    assert reads and all("ak_mc_ld8" in ln for ln in reads), [ln for ln in reads if "ak_mc_ld8" not in ln][:2]
    sp0 = ew_spec(kg, {n: out_axes(g, kg, n) for n in outs}, world=8)
    src0, _ = source(kg, dict(sp0), "k")
    assert "multimem" not in src0 and "ak_mc" not in src0


def test_general_engine_emits_the_peer_axis_read():
    """the O projection with its input folded across devices (rfold): the general generator reads every rank's copy of
    O and of L through the peer table"""
    from autokernel.mesh import candidates as C
    from autokernel.mesh.ir import replicated
    from autokernel.price import machine as PM
    from autokernel.search.boundary import Sources, boundary_specs, joint_tilings, windows
    from autokernel.search.providers import GenProvider, any_skeleton_executable, general_codegen_spec
    from autokernel.workloads.models import llama_decode
    m, _ = PM.load("h100x8")
    g = llama_decode(L=1, B=8, N=8192, e=4096, h=32, kv=8, d=128, f=14336, mesh=(("u", 8),))
    attn = g.op_by_name("attn_0")
    k_split = [t for t in C.tilings(g, attn) if any(a == "k" for _, a, _ in t.map) and not t.mesh_serial]
    src = Sources(g, {"X0": replicated(g, "X0")}, lambda op, t: op.name != "attn_0" or t in k_split)
    w = next(w for w in windows(g) if w.ops == ("wo_0",))
    k = next(k for tl in joint_tilings(g, w) for k in boundary_specs(g, m, w, tl, src)
             if any(str(v).startswith("rfold:") for v in k.modes.values()))
    gen = GenProvider(m, executable=any_skeleton_executable, general=True)
    e = gen.price(g, k)
    assert e is not None and e.codegen[0] == "general"
    kind, sp = general_codegen_spec(g, k, e)
    assert sp["src_modes"] == {"O_0": "peer_axis", "L_0": "peer_axis"}
    assert "sr.peer[" in sp["src"]


def test_multicast_only_on_bf16_tensors():
    """the generator's multicast loads / stores are bf16 vectors: the capability row refuses an fp32 boundary tensor
    (C6's loss), so no candidate the generator cannot emit reaches the MILP (it used to, and export crashed)"""
    from autokernel.price import machine as PM
    from autokernel.search.boundary import windows
    from autokernel.search.caps import CAPS, limit_window
    from autokernel.workloads.registry import workload
    m, _ = PM.load("h100x8")
    g, _ = workload(dict(kind="single", case="C6", shape=dict(M=64, E=64, V=256), mesh=[8]))
    w = next(w for w in windows(g) if w.ops == ("ce",))
    mcst = next(c for c in CAPS if c.mode == "mcst")
    assert g.tensors["loss"].dtype == "fp32" and limit_window(g, mcst, w, "loss", m)


def test_multicast_stored_output_is_produced_gathered():
    """a kernel that multicast-stores its output (mcst) produces it gathered, as the search priced it: the plan's
    transfers start from the kernel entry's layout (no second all-gather after the kernel, and a consumer that needs a
    slice or a zero embed of it reads it for free)"""
    import json
    from autokernel.mesh.schedule import derive_transfers, produced_layout
    from autokernel.search.export import plan_from_json
    from autokernel.workloads.registry import workload
    path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "fixtures", "plans", "mech", "mc_twoshot.json")
    if not os.path.exists(path):
        pytest.skip("fixture missing (python -m autokernel.tools.mech_plans)")
    d = json.load(open(path))
    g, _ = workload(d["workload"])
    asg = plan_from_json(d)
    k = next(k for k in d["kernels"] if "mcst" in (k.get("modes") or {}).values())
    o = next(t for t, v in k["modes"].items() if v == "mcst")
    lay = produced_layout(g, asg, g.producer(o), o)
    assert all(st.kind == "R" for _, st in lay.per_unit)
    assert all(tr.rs.identity for tr in derive_transfers(g, asg) if tr.tensor == o)
