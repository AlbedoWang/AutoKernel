"""tools/check_ops: a task too large to assemble whole on rank 0 (a 70B decode attention: the layer's whole KV cache) is
checked on a slice of an axis its ops never mix.  CPU: the slice axis of each op kind, and the assembly of a slice from
every rank's tile (1-D and 2-D meshes, sharded along / across the sliced axis, replicated)."""
import os

import pytest
import torch

os.environ.setdefault("AK_MACHINE", "h100x8")

from autokernel.mesh.ir import Layout, R, S  # noqa: E402
from autokernel.mesh.regions import full, length, owned, with_axis  # noqa: E402
from autokernel.runtime.xfer import RegionCopy  # noqa: E402
from autokernel.tools.check_ops import place, slice_axis  # noqa: E402
from autokernel.workloads.registry import workload  # noqa: E402

SIZES = dict(B=16, N=256, e=512, h=8, d=64, f=1024, kv=2)


def _decode(mesh):
    g, _ = workload(dict(kind="llama_decode", L=1, sizes=SIZES, world=8, mesh=mesh))
    return g


def test_slice_axis_per_op_kind():
    g = _decode([8])
    attn = g.op_by_name("attn_0")
    x = slice_axis(g, [attn])
    assert x is not None
    for t in list(attn.inputs) + list(attn.outputs):
        assert x in g.tensors[t].axes                       # every operand carries it: never mixed
    assert x not in ("d",) and x != g.tensors["Kc_0"].axes[1]   # not the contracted head dim, not the key axis
    norm = g.op_by_name("norm1_0")
    assert slice_axis(g, [norm]) == "b"                     # the row axis, not the reduced e
    assert slice_axis(g, [g.op_by_name("wo_0")]) in g.tensors["Y_0"].axes
    assert slice_axis(g, [attn, norm]) is None              # no axis common to both


@pytest.mark.parametrize("mesh", [[8], [2, 4]])
def test_slice_assembled_from_tiles(mesh):
    g = _decode(mesh)
    t = "Kc_0"
    axes = g.tensors[t].axes
    x = slice_axis(g, [g.op_by_name("attn_0")])
    shape = tuple(g.axes[a].size for a in axes)
    glob = torch.arange(int(torch.tensor(shape).prod()), dtype=torch.float32).reshape(shape)
    whole = full(g, t)
    names = g.mesh.names
    lays = [Layout(t, "mesh", tuple((u, R) for u in names)),                       # replicated
            Layout(t, "mesh", tuple((u, S(x) if i == 0 else R) for i, u in enumerate(names))),   # along the slice axis
            Layout(t, "mesh", tuple((u, S(axes[1]) if i == len(names) - 1 else R) for i, u in enumerate(names)))]  # across
    if len(names) == 2:
        lays.append(Layout(t, "mesh", ((names[0], S(x)), (names[1], S(axes[1])))))
    n = g.axes[x].size
    for lay in lays:
        for lo, hi in ((0, n // 2), (0, n // 8), (n // 4, n // 2)):
            want = with_axis(whole, x, ((lo, hi),))
            out = torch.full(tuple(length(r) for _, r in want), float("nan"))
            for j in range(g.mesh.world):
                oj = owned(g, lay, j)
                part = RegionCopy(whole, oj).take(glob).contiguous().reshape(-1)       # rank j's tile, flat as broadcast
                place(out, want, oj, part)
            assert torch.equal(out, glob.narrow(axes.index(x), lo, hi - lo)), (str(lay), lo, hi)
        # no slice: the whole tensor
        out = torch.full(shape, float("nan"))
        for j in range(g.mesh.world):
            oj = owned(g, lay, j)
            place(out, whole, oj, RegionCopy(whole, oj).take(glob).contiguous().reshape(-1))
        assert torch.equal(out, glob)


@pytest.mark.parametrize("model", ["llama_decode", "dsv2lite_decode"])
def test_sliced_reference_equals_the_slice_of_the_full_reference(model):
    """the reference of a sliced task runs on sliced_graph (runtime/lib reshapes operands by the graph's axis sizes):
    attention on a slice of its batch x head axis equals the slice of the full attention"""
    from autokernel.runtime import lib
    from autokernel.tools.check_ops import sliced_graph
    if model == "llama_decode":
        g = _decode([8])
    else:
        g, _ = workload(dict(kind="dsv2lite_decode", L=1, first_dense=True, world=8, mesh=[8],
                             sizes=dict(variant="asw", B=16, N=256)))
    attn = next(op for op in g.ops if op.kind == "attention")
    x = slice_axis(g, [attn])
    assert x is not None
    torch.manual_seed(0)
    ins = {t: torch.randn(tuple(g.axes[a].size for a in g.tensors[t].axes)) for t in attn.inputs}
    full_out = lib.run_op(g, attn, ins)
    unit = g.axes[x].size // (g.axes[g.axes[x].parts[0]].size if g.axes[x].parts else g.axes[x].size)
    n = unit * 2
    gs = sliced_graph(g, x, n)
    sl = {t: (v.narrow(g.tensors[t].axes.index(x), 0, n) if x in g.tensors[t].axes else v) for t, v in ins.items()}
    part = lib.run_op(gs, attn, sl)
    for o in attn.outputs:
        if o not in part:
            continue
        want = full_out[o].reshape(tuple(g.axes[a].size for a in g.tensors[o].axes))
        want = want.narrow(g.tensors[o].axes.index(x), 0, n)
        assert torch.allclose(part[o].reshape(want.shape).float(), want.float(), atol=1e-5, rtol=1e-4), o


def test_chunked_relative_error_equals_the_direct_one():
    from autokernel.tools.check_ops import _rel
    torch.manual_seed(1)
    r = torch.randn(1000, 37)
    v = (r + 0.01 * torch.randn_like(r)).bfloat16()
    want = float((v.float() - r).norm() / r.norm())
    assert abs(_rel(v, r, step=777) - want) < 1e-6 * max(1.0, want)
    assert _rel(r, r) == 0.0
