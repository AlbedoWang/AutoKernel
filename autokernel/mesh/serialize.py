"""Persist the constructed graph used by extraction so execution does not repeat saturation or cutting."""
from dataclasses import asdict

from autokernel.kernel.expr import from_json, to_json
from autokernel.mesh.egraph import Extraction
from autokernel.mesh.ir import Axis, Graph, Op, ParamStorage, Tensor


def _roots(roots):
    return dict(names=list(roots), expr=to_json(list(roots.values())))


def _read_roots(data):
    return dict(zip(data["names"], from_json(data["expr"])))


def graph_to_json(g):
    from autokernel.search.export import layout_to_json
    ex = g.extraction
    init = (getattr(g, "meta", None) or {}).get("int_init", {})
    init = {t: init[t] for t in g.inputs if t in init}
    return dict(
        name=g.name, mesh=g.mesh.dims,
        **({"numerics_version": g.numerics_version} if g.numerics_version else {}),
        **({"int_init": init} if init else {}),
        axes=[dict(name=a.name, size=a.size, parts=a.parts, flags=sorted(a.flags), sum_of=a.sum_of) for a in g.axes.values()],
        tensors=[asdict(t) for t in g.tensors.values()],
        params=[dict(param=p.param, resident=layout_to_json(p.resident), flat=p.flat, master_dtype=p.master_dtype,
                     opt_states=p.opt_states, bucket=p.bucket) for p in g.params.values()],
        ops=[dict(name=o.name, kind=o.kind, inputs=o.inputs, outputs=o.outputs, iter_axes=o.iter_axes,
                  contract_axes=o.contract_axes, spec=o.spec, linear_in=o.linear_in, phase=o.phase,
                  roots=_roots(o.roots), stats=list(o.stats)) for o in g.ops],
        inputs=g.inputs, outputs=g.outputs, saved=g.saved, definitions=_roots(g.definitions),
        optional=getattr(g, "optional", {}), recompute_aliases=getattr(g, "recompute_aliases", {}),
        extraction=None if ex is None else dict(outputs=ex.outputs, inputs=ex.inputs, sources=ex.sources,
                                                residents=ex.residents, leaves=sorted(ex.leaves), required=sorted(ex.required),
                                                declared=sorted(ex.declared)))


def graph_from_json(base, data):
    from autokernel.search.export import layout_from_json
    if tuple(tuple(d) for d in data["mesh"]) != base.mesh.dims:
        raise ValueError("constructed extraction graph has a different mesh")
    g = Graph(data["name"], base.mesh)
    g.numerics_version = data.get("numerics_version", 0)
    if g.numerics_version not in (0, 1, 2):
        raise ValueError(f"unsupported numeric semantics version {g.numerics_version}")
    if hasattr(base, "meta"):
        g.meta = base.meta
    if "int_init" in data:
        meta = getattr(g, "meta", None) or {}
        g.meta = dict(meta, int_init={**meta.get("int_init", {}), **data["int_init"]})
    if hasattr(base, "step_inputs"):
        g.step_inputs = base.step_inputs
    g.axes = {a["name"]: Axis(a["name"], a["size"], tuple(a["parts"]), frozenset(a["flags"]), tuple(a["sum_of"]))
              for a in data["axes"]}
    g.tensors = {t["name"]: Tensor(t["name"], tuple(t["axes"]), t["dtype"], t["role"]) for t in data["tensors"]}
    g.params = {p["param"]: ParamStorage(p["param"], layout_from_json(p["param"], p["resident"]), p["flat"],
                                       p["master_dtype"], tuple(p["opt_states"]), p["bucket"]) for p in data["params"]}
    for o in data["ops"]:
        roots = _read_roots(o["roots"])
        g.ops.append(Op(o["name"], o["kind"], tuple(o["inputs"]), tuple(o["outputs"]), tuple(o["iter_axes"]),
                        tuple(o["contract_axes"]), dict(o["spec"]), tuple(o["linear_in"]), o["phase"], roots,
                        {n: roots[n] for n in o["stats"]}))
    g._prod = {t: o for o in g.ops for t in o.outputs}
    g.inputs, g.outputs = list(data["inputs"]), list(data["outputs"])
    g.saved = {n: tuple(ts) for n, ts in data["saved"].items()}
    g.definitions = _read_roots(data["definitions"])
    if data["optional"] or data["recompute_aliases"]:
        g.optional, g.recompute_aliases = dict(data["optional"]), dict(data["recompute_aliases"])
    ex = data["extraction"]
    if ex is not None:
        g.extraction = Extraction({n: tuple(cs) for n, cs in ex["outputs"].items()},
                                  {n: tuple(cs) for n, cs in ex["inputs"].items()},
                                  {n: tuple(ts) for n, ts in ex["sources"].items()}, dict(ex["residents"]),
                                  frozenset(ex["leaves"]), frozenset(ex["required"]), frozenset(ex.get("declared", ())))
    return g
