"""Constructed execution fragments shared by search and task assembly.

Ordinary library ops and block transfers retain their selected bodies and ports. Absorbed edges, serial work,
generated windows, routed collectives and Lamport kernels still need their complete program/buffer constructors.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field, fields
import hashlib
import json

from autokernel.mesh.ir import Illegal, Layout, R, alloc_bytes
from autokernel.mesh.partial import coupled_stat, stat_dims
from autokernel.mesh.placement import Place, xfer_place
from autokernel.mesh.transfer import derive_transfer


@dataclass(frozen=True)
class BufferSpec:
    name: str
    bytes: int
    space: str
    live: tuple


@dataclass(frozen=True)
class Port:
    tensor: str
    layout: Layout
    mode: str = "mat"


@dataclass(frozen=True)
class LibCall:
    impl: str
    args: tuple                      # named arguments in canonical name order
    contract: tuple = ()

    def __post_init__(self):
        object.__setattr__(self, "args", tuple(sorted(self.args, key=lambda item: item[0])))


@dataclass(frozen=True)
class Frag:
    kind: str
    key: tuple
    place: Place
    ins: tuple
    outs: tuple
    body: object
    steps: object
    buffers: tuple
    waits: frozenset
    env: tuple
    digest: str = field(init=False)

    def __post_init__(self):
        data = {f.name: getattr(self, f.name) for f in fields(self) if f.name != "digest"}
        def encode(value):
            if isinstance(value, frozenset):
                return sorted(value)
            return asdict(value)
        encoded = json.dumps(data, sort_keys=True, separators=(",", ":"), default=encode)
        object.__setattr__(self, "digest", hashlib.sha256(encoded.encode()).hexdigest())


def xfer_frag(g, tensor, src, dst, real, p_seg, cons_segs, phases, periodic=False, phase=None):
    """Construct a materialized block transfer or free view; no GPU or executor state is needed.

    The destination declaration is shared with the MILP and arena assembly. XferExec's internal library workspaces
    are not arena buffers yet; migrating those allocations is a separate part of the full ledger.
    """
    if real.kind not in ("ident", "lib", "async"):
        raise Illegal(f"{tensor}: {real.kind} requires an edge program")
    tr = derive_transfer(g, tensor, src, dst)
    if tr.pattern in ("dispatch", "combine"):
        raise Illegal(f"{tensor}: {tr.pattern} requires the routed leaf")
    if tr.merge_dims and tr.merge not in ("", "sum", "max", "lse"):
        raise Illegal(f"{tensor}: unsupported transfer merge {tr.merge}")
    first, last = min(cons_segs), max(cons_segs)
    place = xfer_place(p_seg, first, last, real, phases, periodic)
    ins = [Port(tensor, src)]
    args = [("transfer", tr), ("stream", "comm" if real.kind == "async" else "sm")]
    if tr.merge == "lse" and tr.merge_dims:
        try:
            stat = coupled_stat(g, tensor)
            if stat is not None:
                axes = {a for ax in g.tensors[stat].axes for a in (ax, *g.leaf_axes(ax))}
                stat_layout = Layout(stat, src.level, tuple((u, R if st.kind == "S" and st.axis not in axes else st)
                                                          for u, st in src.per_unit))
                ins.append(Port(stat, stat_layout))
                args.append(("lse_pos", tuple(stat_dims(g, tensor, stat))))
        except NotImplementedError as error:
            raise Illegal(str(error)) from error
    buffers = () if tr.identity else (BufferSpec("dst", alloc_bytes(g, dst), "local", ("xfer",)),)
    key = (tensor, phase or phases[first], str(src), str(dst),
           (real.kind, real.depth, real.chunks, real.deferred, real.sync), p_seg, first, last)
    return Frag("xfer", key, place, tuple(ins), (Port(tensor, dst),),
                LibCall("xfer", tuple(args), (tr.merge, tr.merge_axis)), None, buffers, frozenset(),
                (("mesh", g.mesh.dims), ("dtype", g.tensors[tensor].dtype)))


def op_frag(g, ops, tilings, edges, impl=None):
    """Construct an ordinary library leaf; absorbed edges, serial work and generated windows have separate bodies.

    Output declarations own their allocation footprint. Consumer bindings extend their initial lifetime; library
    workspaces and optimizer state still need to join the common ledger.
    """
    import os
    from autokernel.mesh.ir import layout_of
    from autokernel.mesh.schedule import order
    from autokernel.mesh.shapes import tile_shape
    from autokernel.runtime.dispatch import leaf_dispatch
    if len(ops) != 1 or edges:
        raise Illegal("ordinary library fragment requires one op without absorbed edges")
    op = g.op_by_name(ops[0])
    tiling = tilings[op.name]
    if tiling.mesh_serial:
        raise Illegal(f"{op.name}: serial work requires its step program")
    seg = order(g).index(op.name)
    ins = tuple(Port(t, layout_of(g, t, tiling, "in")) for t in op.inputs)
    outs = tuple(Port(t, layout_of(g, t, tiling, "out")) for t in op.outputs)
    outputs = tuple((p.tensor, tile_shape(g, p.layout), g.tensors[p.tensor].dtype) for p in outs)
    buffers = tuple(BufferSpec(p.tensor, alloc_bytes(g, p.layout), "local", ("seg", seg, seg)) for p in outs
                    if op.phase != "opt")
    return Frag("op", (op.name,), Place(seg, (seg,), (seg,)), ins, outs,
                LibCall(impl or leaf_dispatch(g, op, tiling), (("op", op.name), ("tiling", tiling), ("outputs", outputs))),
                None, buffers, frozenset(), (("mesh", g.mesh.dims), ("lib_only", os.environ.get("AK_LIB_ONLY") == "1")))


def frag_to_json(frag):
    """Serialize constructed library leaves and block transfers, including their body and digest."""
    from autokernel.search.export import layout_to_json, tiling_to_json, transfer_to_json
    if frag.kind not in ("op", "xfer") or frag.steps is not None or (frag.kind == "xfer" and frag.body.impl != "xfer"):
        raise Illegal(f"{frag.kind}: fragment body has no JSON codec")
    def port(p):
        return dict(tensor=p.tensor, layout=layout_to_json(p.layout), mode=p.mode)
    args = dict(frag.body.args)
    if frag.kind == "xfer":
        args["transfer"] = transfer_to_json(args["transfer"])
    else:
        args["tiling"] = tiling_to_json(args["tiling"])
    return dict(kind=frag.kind, key=frag.key, place=asdict(frag.place), ins=[port(p) for p in frag.ins],
                outs=[port(p) for p in frag.outs], body=dict(impl=frag.body.impl, args=args, contract=frag.body.contract),
                steps=None, buffers=[asdict(b) for b in frag.buffers], waits=sorted(frag.waits), env=frag.env,
                digest=frag.digest)


def frag_from_json(data):
    """Load the saved construction without layout projection, transfer derivation or dispatch."""
    from autokernel.search.export import layout_from_json, tiling_from_json, transfer_from_json
    if data["kind"] not in ("op", "xfer") or data["steps"] is not None \
            or (data["kind"] == "xfer" and data["body"]["impl"] != "xfer"):
        raise Illegal(f"{data['kind']}: fragment body has no JSON codec")
    def tuples(value):
        return tuple(tuples(x) for x in value) if isinstance(value, (list, tuple)) else value
    def port(p):
        return Port(p["tensor"], layout_from_json(p["tensor"], p["layout"]), p["mode"])
    place = data["place"]
    codecs = {"transfer": transfer_from_json, "tiling": tiling_from_json}
    args = tuple((k, codecs[k](v) if k in codecs else tuples(v))
                 for k, v in data["body"]["args"].items())
    frag = Frag(data["kind"], tuples(data["key"]), Place(place["seg"], tuples(place["issue"]), tuples(place["live"])),
                tuple(port(p) for p in data["ins"]), tuple(port(p) for p in data["outs"]),
                LibCall(data["body"]["impl"], args, tuples(data["body"]["contract"])), None,
                tuple(BufferSpec(b["name"], b["bytes"], b["space"], tuples(b["live"])) for b in data["buffers"]),
                frozenset(tuples(x) for x in data["waits"]), tuples(data["env"]))
    if frag.digest != data["digest"]:
        raise Illegal(f"fragment digest mismatch: {data['digest']} != {frag.digest}")
    return frag
