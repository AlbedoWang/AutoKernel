"""Opaque local functions (op kind `local_map`, mesh/ir.py), as PyTorch's local_map: a library function that runs on each
unit's shards; the search sees only the shard axes it declares (spec['shard_axes']) and the layouts they project to.
Each function supplies a reference on full tensors (the single-GPU reference, tools/check_ops), the local call on a
unit's shards, and a price model.  The traced models' front end (workloads/aten.py) emits `view`, `stack` and `index`."""
from __future__ import annotations

import torch


def _view(g, op, x, local):
    """the layout change a traced view needs (workloads/aten.py: a view that splits or merges an axis that must stay one
    axis): the input's stored leaves (spec src), read in the view's leaf order (spec perm), as the output's dimensions
    (spec shape); a shard axis (a leading dimension passed through) at its local size"""
    sp = op.spec
    local_sizes = {a: s for a, s in zip(sp["shard_axes"], x.shape)} if local else {}
    src = [local_sizes.get(a, g.axes[a].size) for a in sp["src"]]
    shape = [local_sizes.get(a, s) for a, s in zip(sp["shard_axes"], sp["shape"])] + list(sp["shape"][len(sp["shard_axes"]):])
    return x.reshape(src).permute([sp["src"].index(a) for a in sp["perm"]]).reshape(shape)


def view_reference(g, op, ins, out):
    return _put_local(op, out, _view(g, op, ins[op.inputs[0]], False))


def view_local(g, op, ins, out, meta):
    return _put_local(op, out, _view(g, op, ins[op.inputs[0]], True))


def _put_local(op, out, y):
    o = op.outputs[0]
    if out.get(o) is not None:
        out[o].copy_(y.reshape(out[o].shape))
        return {o: out[o]}
    return {o: y.contiguous()}


def stack_run(g, op, ins, out, meta=None):
    """torch.stack of the inputs (each in its stored order) at the output dimension spec['dim'] (workloads/aten.py)"""
    return _put_local(op, out, torch.stack([ins[t] for t in op.inputs], dim=op.spec["dim"]))


def index_run(g, op, ins, out, meta=None):
    """x[..., i1, i2, ...]: the index tensors (inputs 1..) on x's dimensions from spec['first'] (workloads/aten.py)"""
    from autokernel.runtime.lib import _disjoint

    x = ins[op.inputs[0]]
    first = op.spec["first"]
    indices = tuple(ins[t].long() for t in op.inputs[1:])
    o = op.outputs[0]
    dst = out.get(o)
    if (len(indices) == 1 and indices[0].ndim == 1 and first < x.ndim and dst is not None
            and dst.dtype == x.dtype and dst.shape == x.shape[:first] + indices[0].shape + x.shape[first + 1:]
            and _disjoint(dst, x, *indices)):
        torch.ops.aten.index.Tensor_out(x, [None] * first + list(indices), out=dst)
        return {o: dst}
    key = (slice(None),) * first + indices
    return _put_local(op, out, x[key])


def _io_time(g, op, tiling, m):
    """one read of every input block and one write of the output's"""
    from autokernel.mesh.ir import alloc_bytes, layout_of
    from autokernel.price.leaf_tables import stream_time
    nbytes = sum(alloc_bytes(g, layout_of(g, t, tiling, "in")) for t in op.inputs)
    nbytes += sum(alloc_bytes(g, layout_of(g, t, tiling, "out")) for t in op.outputs)
    return stream_time(m, nbytes) + m.launch("graph")


FUNCTIONS = {
    "view": dict(reference=view_reference, local=view_local, time=_io_time),
    "stack": dict(reference=stack_run, local=stack_run, time=_io_time),
    "index": dict(reference=index_run, local=index_run, time=_io_time),
}


def function(op):
    fn = FUNCTIONS.get(op.spec.get("fn"))
    if fn is None:
        raise NotImplementedError(f"{op.name}: unknown local function {op.spec.get('fn')}")
    return fn


def run(g, op, ins, out, meta, reference):
    """reference: full tensors (the single-GPU reference / tools/check_ops); else one unit's shards under meta['tiling']"""
    fn = function(op)
    if reference or meta is None or "tiling" not in meta:
        return fn["reference"](g, op, ins, out)
    return fn["local"](g, op, ins, out, meta)


def time(g, op, tiling, m):
    return function(op)["time"](g, op, tiling, m)

