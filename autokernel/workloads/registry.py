"""Workload graphs of plan JSONs, traced from the models' upstream code (no solver imports: tools/run.py executes on
machines without gurobipy).
  torch / llama_decode   one decode step of Hugging Face LlamaModel (workloads/llama_torch.py): the head (embedding,
                         rotary tables), L decoder layers with their KV caches and the tail (final norm)"""

MODELS = ("llama_decode",)


def _ends_inputs(g, inl, mesh):
    """input layouts of every graph input: the given ones, the others (the token ids, positions) replicated"""
    from autokernel.mesh.ir import Layout, R
    return {t: inl.get(t) or Layout(t, "mesh", tuple((u, R) for u, _ in mesh)) for t in g.inputs}


def workload(d, *, numerics_version=1):
    """d: {"kind": "torch", "model": one of MODELS, "mesh": [n] (or "world": n), "L", "batch", "ends", "config"}"""
    from autokernel.mesh.ir import Unsupported
    if d.get("kind") != "torch" or d.get("model") not in MODELS:
        raise Unsupported(f"workload {d!r}: only models traced from their upstream code are supported: {MODELS}")
    dims = list(d.get("mesh") or [d.get("world", 2)])
    if len(dims) != 1:
        raise Unsupported("only one-dimensional meshes are supported")
    mesh = (("u", int(dims[0])),)
    from autokernel.workloads.llama_torch import build, io_layouts
    g = build(d.get("config"), d.get("batch"), d.get("L", 1), d.get("ends") or {}, mesh, numerics_version)
    inl, outl = io_layouts(g, mesh)
    return g, dict(input_layouts=_ends_inputs(g, inl, mesh), output_layouts=outl)


def model_workload(model, mesh, batch=None):
    """the whole model: its head, every layer and its tail, on a one-dimensional mesh of `mesh` GPUs"""
    from autokernel.mesh.ir import Unsupported
    if model not in MODELS:
        raise Unsupported(f"{model}: only models traced from their upstream code are supported: {MODELS}")
    from autokernel.workloads.llama_torch import BATCH, LAYERS
    return dict(kind="torch", model=model, batch=batch or BATCH, L=LAYERS, mesh=[int(mesh)],
                ends=dict(head=True, tail=True))


def tag(d):
    """record tag of a workload (tools/run.py)"""
    dims = list(d.get("mesh") or [d.get("world", 2)])
    return f"TORCH {d['model']} L{d.get('L', 1)} B{d.get('batch', '')} W{dims[0]}"
