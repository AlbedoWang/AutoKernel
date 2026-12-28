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
  torch / llama_layer_train   one decoder layer of Hugging Face LlamaModel in a training step, forward and backward
                         (llama_torch.build_layer_train; traced alone only): X0, cos, sin and the gradient dX1 of its
                         output in, X1 and dX0 out, every weight's gradient into its optimizer op
  torch / deepseek_v3_prefill   one layer of a prefill of Hugging Face DeepseekV3Model (workloads/deepseek_torch.py):
                         layer 0 (MLA attention, dense MLP) over a whole context window from position 0 without a cache
  torch / deepseek_v3_decode    one layer of a decode step of the same at a fixed position (the cache's last slot) over
                         a full latent cache: the cache before the step in, after the step's write out
"ends": {} (neither head nor tail) traces one layer alone, forward only -- llama_prefill: its first decoder layer
(llama_torch.build_layer), llama_train: the flavor's first block (titan_train.build_layer), the DeepSeek-V3 models
(deepseek_torch.build_layer, traced only so); llama_layer_train forward and backward (traced only so) -- under a
context-parallel contract: every input and output holding the sequence axis is block-sharded over it;
deepseek_v3_decode under DeepSeek's tensor-parallel deployment instead: every input and output (the hidden state, the
latent cache, which has no head axis) replicated.
The numeric semantics (mesh/semantics) default to version 2 for the DeepSeek-V3 models, 1 for the others."""
import importlib

MODELS = ("llama_decode", "llama_prefill", "wan_t2v", "llama_train", "llama_layer_train", "deepseek_v3_prefill",
          "deepseek_v3_decode")
_BUILDERS = {"llama_decode": "llama_torch", "llama_prefill": "llama_torch", "wan_t2v": "wan_torch"}
_LAYER_ONLY = ("deepseek_v3_prefill", "deepseek_v3_decode")     # traced one layer alone only, numerics v2 by default
_ONE_LAYER = (*_LAYER_ONLY, "llama_layer_train")                 # traced one layer alone only
SEQ_AXIS = "s"                  # the name the layer builders give the sequence dimension of X0


def _layer(d, mesh, numerics_version):
    """the graph of one layer traced alone ("ends": {}) and its sequence-sharded inputs and outputs (a DeepSeek-V3
    decode step's: every output replicated, the inputs left to _ends_inputs)"""
    from autokernel.mesh.ir import Layout, S, Unsupported, replicated
    if d.get("L", 1) != 1:
        raise Unsupported("a layer traced alone: L 1")
    if d["model"] == "llama_prefill":
        from autokernel.workloads import llama_torch
        g = llama_torch.build_layer(d.get("config"), d.get("batch"), mesh, numerics_version)
    elif d["model"] == "llama_layer_train":
        from autokernel.workloads import llama_torch
        g = llama_torch.build_layer_train(d.get("config"), d.get("batch"), mesh, numerics_version)
    elif d["model"] == "llama_train":
        if d.get("batch", 1) != 1:
            raise Unsupported("llama_train: one document (batch 1)")
        from autokernel.workloads import titan_train
        g = titan_train.build_layer(d.get("flavor"), d.get("seq"), mesh, numerics_version)
    elif d["model"] in _LAYER_ONLY:
        from autokernel.workloads import deepseek_torch
        decode = d["model"] == "deepseek_v3_decode"
        g = deepseek_torch.build_layer(d.get("config"), d.get("batch"), mesh, numerics_version, decode)
        if decode:
            return g, ({}, {t: replicated(g, t) for t in g.outputs})
    else:
        raise Unsupported(f"{d['model']}: no layer traced alone")
    axis = g.axes[SEQ_AXIS]
    shard = S(axis.parts[0] if axis.parts else SEQ_AXIS)
    per_unit = tuple((u, shard) for u, _ in mesh)
    io = [{t: Layout(t, "mesh", per_unit) for t in ts if SEQ_AXIS in g.tensors[t].axes}
          for ts in (g.inputs, g.outputs)]
    return g, io


def _ends_inputs(g, inl, mesh):
    """input layouts of every graph input: the given ones, the others (the token ids, positions) replicated"""
    from autokernel.mesh.ir import Layout, R
    return {t: inl.get(t) or Layout(t, "mesh", tuple((u, R) for u, _ in mesh)) for t in g.inputs}


def workload(d, *, numerics_version=None):
    """d: {"kind": "torch", "model": one of MODELS, "mesh": [n] (or "world": n), [a, b] for layers, "L", "batch", "ends", "config"};
    llama_train: {"flavor", "L", "seq"} (batch 1).  numerics_version None: the model's default"""
    from autokernel.mesh.ir import Unsupported, make_mesh
    if d.get("kind") != "torch" or d.get("model") not in MODELS:
        raise Unsupported(f"workload {d!r}: only models traced from their upstream code are supported: {MODELS}")
    dims = list(d.get("mesh") or [d.get("world", 2)])
    if len(dims) not in (1, 2) or any(int(n) < 1 for n in dims):
        raise Unsupported(f"expected one or two positive mesh dimensions, got {dims}")
    mesh = make_mesh(tuple(map(int, dims))).dims
    if numerics_version is None:
        numerics_version = 2 if d["model"] in _LAYER_ONLY else 1
    ends = d.get("ends")
    if ends is not None and not (ends.get("head") or ends.get("tail")):
        g, (inl, outl) = _layer(d, mesh, numerics_version)
        return g, dict(input_layouts=_ends_inputs(g, inl, mesh), output_layouts=outl)
    if len(dims) != 1:
        raise Unsupported("two-dimensional meshes require a layer traced alone (ends {})")
    if d["model"] in _ONE_LAYER:
        raise Unsupported(f"{d['model']}: one layer traced alone only (ends {{}})")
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
    if model in _ONE_LAYER:
        raise Unsupported(f"{model}: one layer traced alone only (ends {{}})")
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
