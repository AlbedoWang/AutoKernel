"""Workload graphs for plan JSONs (no solver imports: tools/run.py executes on machines without gurobipy).
  w1      L pre-norm transformer layers (attention + gated MLP); s_dist block | zz (zigzag sequence shards of the
          inputs); attn head (attention tiled over heads only: tensor parallel) | any (heads or sequence: the
          context-parallel leaf).  W2 = w1 at long sequence (M 32k / 64k) with s_dist zz, attn any.
  w3      MoE layer (attention + 128 routed experts top-8) with the recorded Qwen3-30B-A3B routing
  single  the single-op co-design cases of workloads/single_op.py (C1 C2 C3 C4 C7 W4)
  variant attention variants under a sequence split (workloads/variants.py: softcap / sigmoid / diff, prefill | decode)"""


def _ends_inputs(g, inl, mesh):
    """input layouts of every graph input: the given ones, the others (a decode step's stream, the token ids / labels
    of a model's ends, the vocabulary ids) replicated"""
    from autokernel.mesh.ir import Layout, R
    return {t: inl.get(t) or Layout(t, "mesh", tuple((u, R) for u, _ in mesh)) for t in g.inputs}


def _attention_tiling(axes, *, backward=False):
    """Apply the workload's mesh policy to attention cuts in the graph being searched."""
    from autokernel.kernel.expr import canon
    from autokernel.mesh.classify import _attention_bwd_expression, _attention_expression

    matches = {}

    def allowed(op, tiling):
        if all(a in axes for _, a, _ in tiling.map) or not op.roots:
            return True
        key = (tuple((name, root.id) for name, root in op.roots.items()), tuple(op.stats), op.outputs)
        if key not in matches:
            roots = dict(zip(op.roots, canon(list(op.roots.values()))))
            matches[key] = (_attention_expression(op, roots) is not None
                            or backward and _attention_bwd_expression(op, roots) is not None)
        return not matches[key]

    return allowed


def workload(d):
    """d['world'] (default 2): GPUs of the one-dimensional mesh u; d['mesh']: sizes of an N-D mesh (dims a, b, c, ...,
    high to low), e.g. [2, 2, 2] -- inputs are then sequence-sharded over every dim"""
    from autokernel.mesh.ir import BLOCK, ZIGZAG, Layout, R, S, Unsupported, sharded
    if d.get("mesh") and len(d["mesh"]) > 1:
        if len(d["mesh"]) > 2:
            raise Unsupported("meshes of more than 2 dims are not implemented")
        mesh = tuple(("ab"[i], int(n)) for i, n in enumerate(d["mesh"]))
    elif d.get("mesh"):
        mesh = (("u", int(d["mesh"][0])),)
    else:
        mesh = (("u", int(d.get("world", 2))),)
    if d["kind"] in ("w1", "w3"):
        if d["kind"] == "w1":
            from autokernel.workloads.transformer_layer import build as w1
            g = w1(L=d["L"], M=d["M"], mesh=mesh)
        else:
            from autokernel.workloads.moe_layer import build as w3, trace_idx
            from autokernel.paths import trace
            if d.get("per_layer_routing"):      # a model stack: each layer routed by its own recorded layer
                idx = {l: trace_idx(trace("moe_qwen3_30b.npz"), d["M"], layer=l) for l in range(d.get("L", 1))}
            else:
                idx = trace_idx(trace("moe_qwen3_30b.npz"), d["M"])
            g = w3(L=d.get("L", 1), M=d["M"], idx=idx, mesh=mesh, per_layer_routing=bool(d.get("per_layer_routing")),
                   ends=d.get("ends"))
        if not d.get("fwd_only"):
            from autokernel.mesh.autodiff import backward
            backward(g)
        sd = ZIGZAG if d.get("s_dist") in ("zz", "zigzag") else BLOCK
        attn_axes = ("h",) if d.get("attn", "head") == "head" else ("h", "s")
        def seq_shard(t):
            if len(mesh) == 1:
                return sharded(g, t, "u", "s", sd)
            return Layout(t, "mesh", tuple((u, S("s", sd)) for u, _ in mesh))
        kw = dict(input_layouts=_ends_inputs(g, {t: seq_shard(t) for t in g.inputs if "s" in g.tensors[t].axes}, mesh),
                  tiling_filter=_attention_tiling(attn_axes, backward=True))
        return g, kw
    if d["kind"] == "llama":
        from autokernel.workloads.llama import build as llama
        sizes = dict(d.get("sizes", {}))
        g = llama(L=d.get("L", 1), mesh=mesh, ends=d.get("ends"), **sizes)
        if not d.get("fwd_only", True):
            from autokernel.mesh.autodiff import backward
            backward(g)
        kw = dict(input_layouts=_ends_inputs(g, {t: Layout(t, "mesh", tuple((u, S("b")) for u, _ in mesh)) for t in g.inputs
                                                 if "b" in g.tensors[t].axes}, mesh))
        return g, kw
    if d["kind"] == "single":
        from autokernel.workloads import single_op as SO
        g, inl, outl = SO.build(d["case"], d["shape"], mesh=mesh)
        kw = dict(input_layouts=inl, output_layouts=outl, d_max=1)
        if d["case"] == "C5":          # attention over heads or (zigzag) sequence shards: the context-parallel leaf
            kw["tiling_filter"] = _attention_tiling(("h", "s"))
        return g, kw
    if d["kind"] == "llama_decode":
        # Llama-3 decode step, L layers (workloads/models.py); the requests' tokens replicated into the first layer
        from autokernel.workloads.models import llama_decode
        g = llama_decode(L=d.get("L", 1), mesh=mesh, ends=d.get("ends"), **dict(d.get("sizes", {})))
        return g, dict(input_layouts=_ends_inputs(g, {}, mesh))
    if d["kind"] == "dsv2lite_decode":
        # DeepSeek-V2-Lite decode step, L layers (workloads/models.py): absorbed MLA + dense layer 0 + MoE layers
        from autokernel.workloads.models import dsv2lite_decode
        sz = dict(d.get("sizes", {}))
        g = dsv2lite_decode(L=d.get("L", 1), mesh=mesh, first_dense=d.get("first_dense", True), ends=d.get("ends"), **sz)
        return g, dict(input_layouts=_ends_inputs(g, {}, mesh))
    if d["kind"] == "variant":
        # attention variants under a sequence split (workloads/variants.py, tier 2b)
        from autokernel.workloads.variants import build as vb
        kw_ = {k: v for k, v in d.items() if k in ("mode", "S", "B", "N", "H", "Hq", "Hkv", "D")}
        g, inl, outl = vb(d["variant"], mesh=mesh, **kw_)
        kw = dict(input_layouts=inl, output_layouts=outl, d_max=1)
        if kw_.get("mode", "prefill") == "prefill":    # attention over heads or (zigzag) sequence shards, as C5
            kw["tiling_filter"] = _attention_tiling(("h", "s"))
        return g, kw
    if d["kind"] == "mirage":
        # one of Mirage's six benchmarks at Mirage's shapes (workloads/mirage_bench.py), one GPU
        from autokernel.workloads.mirage_bench import build as mb
        g = mb(d["name"], bs=d.get("bs", 1), mesh=mesh)
        rep = lambda t: Layout(t, "mesh", tuple((u, R) for u, _ in mesh))     # noqa: E731
        return g, dict(input_layouts={t: rep(t) for t in g.inputs}, output_layouts={"O": rep("O")}, d_max=1)
    if d["kind"] == "mla":
        # One specification; contraction order and derived residency are solver decisions.
        from autokernel.workloads.mla import build as mla
        if d.get("variant") is not None:
            raise ValueError("legacy MLA alternatives require a new plan from the common specification")
        g = mla(B=d.get("B", 32), N=d.get("N", 8192), mesh=mesh)
        rep = lambda t: Layout(t, "mesh", tuple((u, R) for u, _ in mesh))     # noqa: E731
        return g, dict(input_layouts={t: rep(t) for t in g.inputs}, output_layouts={"out": rep("out")}, d_max=1)
    raise KeyError(d["kind"])


def tag(d):
    """record tag of a workload (tools/run.py): 'W1 L1 M8192[/fwd]', 'W2 ...', 'W3 M4096[/fwd]', 'C4 B1 ...'
    (' W8' appended on a mesh other than 2)"""
    w = int(d.get("world", 2))
    mesh = (f" mesh{'x'.join(map(str, d['mesh']))}" if d.get("mesh") and (len(d["mesh"]) > 1 or d["mesh"][0] != w)
            else "")
    return _tag(d) + (f" W{w}" if w != 2 else "") + mesh


def _tag(d):
    if d["kind"] == "w1":
        case = "W2" if d.get("s_dist") in ("zz", "zigzag") else "W1"
        return f"{case} L{d['L']} M{d['M']}" + ("/fwd" if d.get("fwd_only") else "")
    if d["kind"] == "w3":
        return f"W3 M{d['M']}" + ("/fwd" if d.get("fwd_only") else "")
    if d["kind"] == "llama":
        sz = d.get("sizes", {})
        return f"LLAMA L{d.get('L', 1)} " + " ".join(f"{k}{v}" for k, v in sz.items()) + ("/fwd" if d.get("fwd_only", True) else "")
    if d["kind"] in ("llama_decode", "dsv2lite_decode"):
        sz = d.get("sizes", {})
        name = "LLAMA-DECODE" if d["kind"] == "llama_decode" else "DSV2LITE-DECODE"
        return f"{name} L{d.get('L', 1)} " + " ".join(f"{k}{v}" for k, v in sz.items())
    if d["kind"] == "variant":
        return f"VAR {d['variant']} {d.get('mode', 'prefill')} " + " ".join(
            f"{k}{d[k]}" for k in ("S", "B", "N", "H", "Hq", "Hkv", "D") if k in d)
    if d["kind"] == "mirage":
        return f"MIRAGE {d['name']} bs{d.get('bs', 1)}"
    if d["kind"] == "mla":
        return f"MLA B{d.get('B', 32)} N{d.get('N', 8192)}"
    return f"{d['case']} " + " ".join(f"{k}{v}" for k, v in d["shape"].items())
