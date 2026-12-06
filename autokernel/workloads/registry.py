"""Workload graphs of plan JSONs, traced from the models' upstream code (no solver imports: tools/run.py executes on
machines without gurobipy).
  torch / llama_decode   one decode step of Hugging Face LlamaModel (workloads/llama_torch.py): the head (embedding,
                         rotary tables), L decoder layers with their KV caches and the tail (final norm)
  torch / llama_prefill  one prefill of Hugging Face LlamaForCausalLM (workloads/llama_torch.py): a whole context window
                         (config max_position_embeddings tokens per sequence) from position 0 without a cache, the LM
                         head at every position, logits held sharded over the vocabulary
  torch / wan_t2v        one denoising-step forward of diffusers' WanTransformer3DModel, batch 1 (workloads/wan_torch.py):
                         the head (patchify, timestep / text embeddings, rotary tables), L blocks and the tail
                         (output norm, projection, unpatchify)
  torch / llama_train    one training step of TorchTitan's Llama3 (workloads/titan_train.py): forward, backward and
                         Adam over one document of `seq` tokens (batch 1), the flavor's first L layers
"ends": {} (neither head nor tail) traces one layer alone, forward only -- llama_prefill: its first decoder layer
(llama_torch.build_layer), llama_train: the flavor's first block (titan_train.build_layer) -- under a
context-parallel contract: every input and output holding the sequence axis is block-sharded over it."""
import importlib

MODELS = ("llama_decode", "llama_prefill", "wan_t2v", "llama_train")
_BUILDERS = {"llama_decode": "llama_torch", "llama_prefill": "llama_torch", "wan_t2v": "wan_torch"}
SEQ_AXIS = "s"                  # the name both layer builders give the sequence dimension of X0


def _layer(d, mesh, numerics_version):
    """the graph of one layer traced alone ("ends": {}) and its sequence-sharded inputs and outputs"""
    from autokernel.mesh.ir import Unsupported, sharded
    if d.get("L", 1) != 1:
        raise Unsupported("a layer traced alone: L 1")
    if d["model"] == "llama_prefill":
        from autokernel.workloads import llama_torch
        g = llama_torch.build_layer(d.get("config"), d.get("batch"), mesh, numerics_version)
    elif d["model"] == "llama_train":
        if d.get("batch", 1) != 1:
            raise Unsupported("llama_train: one document (batch 1)")
        from autokernel.workloads import titan_train
        g = titan_train.build_layer(d.get("flavor"), d.get("seq"), mesh, numerics_version)
    else:
        raise Unsupported(f"{d['model']}: no layer traced alone")
    (unit, _), = mesh
    io = [{t: sharded(g, t, unit, SEQ_AXIS) for t in ts if SEQ_AXIS in g.tensors[t].axes}
          for ts in (g.inputs, g.outputs)]
    return g, io


def _ends_inputs(g, inl, mesh):
    """input layouts of every graph input: the given ones, the others (the token ids, positions) replicated"""
    from autokernel.mesh.ir import Layout, R
    return {t: inl.get(t) or Layout(t, "mesh", tuple((u, R) for u, _ in mesh)) for t in g.inputs}


def workload(d, *, numerics_version=1):
    """d: {"kind": "torch", "model": one of MODELS, "mesh": [n] (or "world": n), "L", "batch", "ends", "config"};
    llama_train: {"flavor", "L", "seq"} (batch 1)"""
    from autokernel.mesh.ir import Unsupported
    if d.get("kind") != "torch" or d.get("model") not in MODELS:
        raise Unsupported(f"workload {d!r}: only models traced from their upstream code are supported: {MODELS}")
    dims = list(d.get("mesh") or [d.get("world", 2)])
    if len(dims) != 1:
        raise Unsupported("only one-dimensional meshes are supported")
    mesh = (("u", int(dims[0])),)
    ends = d.get("ends")
    if ends is not None and not (ends.get("head") or ends.get("tail")):
        g, (inl, outl) = _layer(d, mesh, numerics_version)
        return g, dict(input_layouts=_ends_inputs(g, inl, mesh), output_layouts=outl)
    if d["model"] == "llama_train":
        if d.get("batch", 1) != 1:
            raise Unsupported("llama_train: one document per step (batch 1)")
        from autokernel.workloads import titan_train
        g = titan_train.build(d.get("flavor"), d.get("L"), d.get("seq"), mesh, numerics_version)
        inl, outl = titan_train.io_layouts(g, mesh)
        return g, dict(input_layouts=_ends_inputs(g, inl, mesh), output_layouts=outl)
    builder = importlib.import_module(f"autokernel.workloads.{_BUILDERS[d['model']]}")
    extra = dict(prefill=True) if d["model"] == "llama_prefill" else {}
    g = builder.build(d.get("config"), d.get("batch"), d.get("L", 1), d.get("ends") or {}, mesh, numerics_version,
                      **extra)
    inl, outl = builder.io_layouts(g, mesh)
    return g, dict(input_layouts=_ends_inputs(g, inl, mesh), output_layouts=outl)


def model_workload(model, mesh, batch=None):
    """the whole model: its head, every layer and its tail, on a one-dimensional mesh of `mesh` GPUs"""
    from autokernel.mesh.ir import Unsupported
    if model not in MODELS:
        raise Unsupported(f"{model}: only models traced from their upstream code are supported: {MODELS}")
    if model == "llama_train":
        from autokernel.workloads.titan_train import FLAVOR, SEQ
        return dict(kind="torch", model=model, flavor=FLAVOR, seq=SEQ, batch=batch or 1, mesh=[int(mesh)])
    builder = importlib.import_module(f"autokernel.workloads.{_BUILDERS[model]}")
    return dict(kind="torch", model=model, batch=batch or builder.BATCH, L=builder.LAYERS, mesh=[int(mesh)],
                ends=dict(head=True, tail=True))


def tag(d):
    """record tag of a workload (tools/run.py)"""
    dims = list(d.get("mesh") or [d.get("world", 2)])
    return f"TORCH {d['model']} L{d.get('L', 1)} B{d.get('batch', '')} W{dims[0]}"
