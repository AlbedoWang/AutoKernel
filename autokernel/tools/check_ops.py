"""G5 for plans too large for a single-GPU reference of the whole step (70B models, a training step, a MoE model): every
computing task checked on its own.  One eager step; around each task that computes ops (a library op, a generated
kernel or kernel program, a serial / step program) every rank's buffers of the task's inputs (before it) and outputs
(after it) are assembled into global tensors (partials merged over their group); rank 0 runs the task's ops in fp32
on the assembled inputs with library or torch references and compares with the assembled outputs. Memory is
one task's global tensors, not the step's; errors do not accumulate through the layers (each op starts from what the
plan computed).  The transfers between tasks are checked too ("edge" rows): an input assembled before a task is compared
with the value its producing task's output assembled to (a fixed sample of the global tensor), a parameter or step input
with its seeded value.  Synchronization is per stream plus an NCCL token all-reduce (a device-side barrier), never a device-wide
synchronize: a task issued earlier on the other stream may spin on one issued later.
A task whose global tensors do not fit on rank 0 next to the plan (a 70B decode attention: the layer's whole KV cache) is
checked on a slice of an axis its ops never mix (attention: the batch x KV-head axis every operand carries; einsum /
elementwise: an output axis; rowwise: an output axis that is not the reduced one): only that slice of every tensor
holding the axis is assembled ("sliced" rows; its transfers are not compared with full-tensor samples).
Adam updates are checked on every rank's local operands and persistent state, using an independent torch update.
Each Adam output's reported error is the maximum of the rank-local relative errors.
Not checked (counted): ops whose buffers are routed (MoE dispatch rows) or cannot be assembled from regions,
other optimizer updates, tasks too large even as the smallest slice. Row-chunked library programs are checked
from the first chunk's input boundary through the last chunk's completed output boundary.
usage: torchrun --nproc_per_node=8 -m autokernel.tools.check_ops --plan p.json [--tol 3e-2] [--out rows.jsonl]"""
import argparse
import json
import os

import torch
import torch.distributed as dist

CHECKED_KINDS = ("op", "kernel", "serial", "steps", "tgemm", "tgemm_push", "trowwise")


def _device_barrier():
    """every rank's work enqueued so far on its current stream is complete before what is enqueued after (no host wait)"""
    tok = torch.zeros(1, device="cuda")
    dist.all_reduce(tok)


def _rel(v, r, step=1 << 26):
    """||v - r|| / ||r|| in fp32 chunks (no full-size fp32 copies of a large output next to the plan's arena)"""
    import math
    from autokernel.runtime.norms import check_norms

    v, r = v.reshape(-1), r.reshape(-1)
    num = den = 0.0
    for i in range(0, v.numel(), step):
        a, b = v[i:i + step].float(), r[i:i + step].float()
        delta, scale = check_norms(a, b)
        num += delta
        den += scale
    return math.sqrt(num) / (math.sqrt(den) + 1e-12)


def _adam_reference(grad, master, m, v, step, weight_dtype):
    """Form the next weight, state and counter without overwriting any task input."""
    from autokernel.mesh.semantics import ADAM

    grad = grad.reshape_as(master).float()
    next_step = step + 1
    b1, b2 = ADAM["betas"]
    m1 = torch.lerp(m, grad, 1 - b1)
    v1 = v.mul(b2).addcmul_(grad, grad, value=1 - b2)
    denom = (v1 / (1 - b2 ** next_step)).sqrt_().add_(ADAM["eps"])
    master1 = torch.addcdiv(master, m1 / (1 - b1 ** next_step), denom, value=-ADAM["lr"])
    return master1.to(weight_dtype), master1, m1, v1, next_step


def _avail():
    """bytes this process can still allocate: the device's free memory plus what torch's caching allocator holds unused
    (a large sliced task leaves its blocks cached; the device then reports them as used)"""
    return torch.cuda.mem_get_info()[0] + torch.cuda.memory_reserved() - torch.cuda.memory_allocated()


def gather(interp, bid, t, sl=None, seg=None):
    """Rank 0: the global tensor held by bid, with partials reconstructed using their merge contract.
    Other ranks get None. Every rank gets 'skip' when the layout or its required statistic is unavailable.
    sl = (axis, lo, hi): only that slice of the axis (when t has it)."""
    from autokernel.mesh.ir import Layout, State
    from autokernel.mesh.regions import full, length, owned, with_axis
    from autokernel.runtime.interp import layout_from_str
    g = interp.g
    try:
        lay = layout_from_str(g, t, interp.plan.buffer(bid).layout)
    except Exception:
        return "skip"
    if any(st.kind == "S" and st.dist is not None and st.dist.kind == "routed" for _, st in lay.per_unit):
        return "skip"
    Pd = tuple(u for u in g.mesh.names if lay.state(u).kind == "P")
    if Pd:
        try:
            x = interp._merge_checked_partial(bid, t, lay, seg)
        except (ValueError, NotImplementedError):
            return "skip"
        lay = Layout(t, "mesh", tuple((u, State("R") if st.kind == "P" else st) for u, st in lay.per_unit))
    else:
        x = interp.buf[bid].contiguous()
    whole = full(g, t)
    want = with_axis(whole, sl[0], ((sl[1], sl[2]),)) if sl is not None and sl[0] in g.tensors[t].axes else whole
    shape = tuple(length(r) for _, r in want)
    out = torch.empty(shape, dtype=x.dtype, device=x.device) if interp.rank == 0 else None
    part = torch.empty_like(x)
    for j in range(interp.world):
        if j == interp.rank:
            part.copy_(x)
        dist.broadcast(part, src=j)
        if out is not None:
            place(out, want, owned(g, lay, j), part)
    return out


def place(out, want, oj, part):
    """write the piece of region `want` (held densely by out) that rank j's tile `part` (region oj) holds"""
    from autokernel.mesh.regions import intersect, length
    from autokernel.runtime.xfer import RegionCopy
    cut = intersect(oj, want)
    if cut is not None:
        dense = part.reshape(tuple(length(r) for _, r in oj))
        RegionCopy(want, cut).put(out, RegionCopy(oj, cut).take(dense))


def _reference_op(g, op, operands):
    from autokernel.mesh.ir import Unsupported
    from autokernel.mesh.semantics import _leaf_axes
    from autokernel.runtime.dispatch import library_op
    from autokernel.runtime.expression import _evaluate
    from autokernel.runtime.lib import _run_bound_op

    try:
        bound = library_op(g, op)
    except Unsupported:
        if not op.roots:
            raise
        outputs = {}
        for name in op.outputs:
            axes = _leaf_axes(g, name, op)
            shape = tuple(g.axes[a].size for a in g.tensors[name].axes)
            outputs[name] = _evaluate(g, op.roots[name], operands.__getitem__, axes).reshape(shape)
        return outputs
    return _run_bound_op(g, bound, operands)


def slice_axis(g, ops):
    """An output axis whose elements can be checked on a slice without changing the expression."""
    from autokernel.kernel.expr import Concat, Mask, Reduce, Restrict, Tensor, walk
    from autokernel.mesh.semantics import _leaf_axes

    def leaves(a):
        return set(g.leaf_axes(a))

    common = None
    for op in ops:
        if not op.roots:
            return None
        unsafe = set()
        for node in walk(op.roots.values()):
            if isinstance(node, Reduce):
                unsafe.update(leaves(node.axis))
            elif isinstance(node, Mask):
                unsafe.update(leaves(node.row_axis) | leaves(node.col_axis))
            elif isinstance(node, Concat):
                unsafe.update(leaves(node.axis))
                for a, _ in node.parts:
                    unsafe.update(leaves(a))
            elif isinstance(node, Restrict):
                unsafe.update(leaves(node.axis) | leaves(node.part))
            elif isinstance(node, Tensor) and node.name in g.tensors:
                for storage, logical in zip(_leaf_axes(g, node.name), node.axes):
                    if storage != logical:
                        unsafe.update(leaves(storage) | leaves(logical))
        for o in op.outputs:
            for storage, logical in zip(_leaf_axes(g, o), _leaf_axes(g, o, op)):
                if storage != logical:
                    unsafe.update(leaves(storage) | leaves(logical))
        s = {a for a in set.intersection(*(set(g.tensors[o].axes) for o in op.outputs)) if not leaves(a) & unsafe}
        common = s if common is None else common & s
    if not common:
        return None
    # an axis sharing leaf parts with another axis of an operand (a composite's part used on its own) is not cut
    used = {a for op in ops for t in list(op.inputs) + list(op.outputs) for a in g.tensors[t].axes}
    common = {x for x in common if not any(a != x and leaves(a) & leaves(x) for a in used)}
    if not common:
        return None
    return max(sorted(common), key=lambda a: g.axes[a].size)       # the longest: the finest slices


def sliced_graph(g, x, n):
    """the graph with axis x of size n (a composite x: its leading part shrinks; every composite axis recomputed) -- the
    reference evaluates a slice's ops on it (runtime/lib reshapes operands by the graph's axis sizes)"""
    import copy
    import dataclasses
    import math
    g2 = copy.copy(g)
    g2.__dict__ = {k: v for k, v in g.__dict__.items() if not k.endswith("_memo")}
    g2.axes = dict(g.axes)
    ax = g.axes[x]
    if ax.parts:
        lead, unit = ax.parts[0], ax.size // g.axes[ax.parts[0]].size
        g2.axes[lead] = dataclasses.replace(g.axes[lead], size=n // unit)
    else:
        g2.axes[x] = dataclasses.replace(ax, size=n)
    for a, v in list(g2.axes.items()):                  # (insertion order: a composite after its parts)
        if v.parts:
            g2.axes[a] = dataclasses.replace(v, size=math.prod(g2.axes[q].size for q in v.parts))
    return g2


def sample(x, k=1 << 16):
    """a fixed set of up to k elements of a global tensor (the same indices for the same shape), fp32 unless integer"""
    f = x.reshape(-1)
    if f.numel() > k:
        f = f[torch.arange(k, dtype=torch.int64, device=f.device) * (f.numel() - 1) // (k - 1)]   # exact integers
    return f if not f.is_floating_point() else f.float()


def task_io(g, t, plan=None):
    """(op names, {input tensor: buffer}, {output tensor: buffer}) of a computing task; a kernel program's inputs exclude
    what its members produce"""
    if t.kind == "kernel" and "program" in t.args:
        names, ins, outs = [], {}, {}
        for m in t.args["program"]:
            names += list(m["ops"])
            for tn, b in m["ins"].items():
                if tn not in outs:
                    ins.setdefault(tn, b)
            outs.update(m["outs"])
        return names, ins, outs
    a = t.args
    names = list(a.get("ops") or ([a["op"]] if a.get("op") else []))
    ins, outs = dict(a.get("ins") or {}), dict(a.get("outs") or {})
    if t.kind == "trowwise":
        frag = a.get("frag")
        if frag is not None:
            names = [*frag["key"][1:], *names]
        elif (residuals := a["trowwise"].get("extra")):
            original = g.op_by_name(a["op"]).inputs[0]
            names.insert(0, g.producer(original).name)
            ins.pop(original, None)
            for bid in (a["trowwise"]["own"], *residuals):
                ins[plan.buffer(bid).tensor] = bid
    if t.kind == "op_chunk" or (t.kind == "steps" and names and a.get("program") in ("gather", "scatter")):
        # A gather's full staging tile is incomplete before the program; a scatter's full partial scratch is
        # incomplete after it. Check the declared owner views at the program boundary, not those internal buffers.
        from autokernel.mesh.egraph import value_sources
        block_rows = a["block_rows"] if t.kind == "steps" else a["row_chunk"]["block_rows"]
        def owner_view(tensor, parent, mode, required=True):
            sources = {tensor, *value_sources(g, tensor)}
            ids = [b.id for b in plan.buffers if b.tensor in sources and b.alias == (parent, mode, block_rows)]
            if not ids and not required:
                return parent
            if len(ids) != 1:
                raise RuntimeError(f"{t.id}: expected one {tensor} owner view of {parent}, got {ids}")
            return ids[0]
        if t.kind == "op_chunk":
            # A gathered input's owner view is valid before any foreign chunk has arrived.
            ins = {tn: owner_view(tn, b, "rank_block", required=False) for tn, b in ins.items()}
            if "acc" in a:
                outs = {tn: owner_view(tn, a["acc"]["recv"], "rows0") for tn in outs}
        elif a["program"] == "gather":
            source = a.get("src")
            ins = {tn: (source or owner_view(tn, b, "rank_block")) if b == a["G"] else b for tn, b in ins.items()}
        elif a["program"] == "scatter":
            outs = {tn: owner_view(tn, a["recv"], "rows0") for tn in outs}
    return names, ins, outs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--plan", required=True)
    ap.add_argument("--tol", type=float, default=3e-2)
    ap.add_argument("--max_gib", type=float, default=20.0, help="skip a task whose global fp32 tensors exceed this")
    ap.add_argument("--out", default="")
    ap.add_argument("--verbose", action="store_true")
    ap.add_argument("--legacy", action="store_true", help="plans saved before constructed fragments (re-derived tasks)")
    args = ap.parse_args()
    rank, world = int(os.environ["RANK"]), int(os.environ["WORLD_SIZE"])
    torch.cuda.set_device(rank)
    from autokernel.runtime.nccl_env import configure_nccl
    configure_nccl()
    dist.init_process_group("nccl", device_id=torch.device("cuda", rank))
    from autokernel.mesh.schedule import apply_recompute
    from autokernel.runtime import lib
    from autokernel.runtime.harness import LazyValues
    from autokernel.runtime.interp import Interpreter
    from autokernel.runtime.lower import lower
    from autokernel.search import export
    from autokernel.workloads.registry import workload
    d = json.load(open(args.plan))
    g, _ = workload(d["workload"])
    asg = export.plan_from_json(d)
    asg.kernels = d.get("kernels", [])
    if args.legacy:                                 # a plan saved before constructed fragments: re-derived tasks
        g, asg = apply_recompute(g, asg)
        plan = lower(g, asg, pred_us=d.get("pred_us", 0.0), pred_peak=d.get("pred_peak_bytes", 0.0))
    else:                                           # the saved fragments as selected, on the graph that was solved
        from autokernel.mesh.recompute import for_assignment
        from autokernel.runtime.lower import assemble
        g = for_assignment(g, asg)
        plan = assemble(g, asg, pred_us=d.get("pred_us", 0.0), pred_peak=d.get("pred_peak_bytes", 0.0))
    # the libraries' handles and workspaces before the plan's arena takes the memory (a 70B decode plan leaves ~15 GB)
    a = torch.randn(64, 64, device="cuda")
    (a @ a).sum().item()
    (a.bfloat16() @ a.bfloat16()).sum().item()
    q = torch.randn(1, 2, 64, 64, device="cuda", dtype=torch.bfloat16)
    torch.nn.functional.scaled_dot_product_attention(q, q, q).sum().item()
    values = LazyValues(g, 0, device="cuda")
    it = Interpreter(g, plan, rank, world, values, asg)      # no global host copies
    torch.cuda.synchronize()
    dist.barrier()
    rows = []
    seen = {}                                   # rank 0: tensor -> sample of its last produced global value
    ref_lowp = [0]                              # reference ops evaluated on bf16 operands (fp32 copies would not fit)
    skipped = dict(not_assembled=0, chunked=0, opt=0, big=0, seed_edge_big=0, ref_oom=0)
    sliced = [0]                                # tasks checked on a slice of an axis their ops never mix
    base = it.run_task
    chunks = {}
    for task in it.issue:
        if task.kind == "op_chunk":
            chunks.setdefault(task.args["op"], []).append(task)
    chunk_inputs = {}

    def gbytes(tn, esize=4):
        n = esize
        for a in g.tensors[tn].axes:
            n *= g.axes[a].size
        return n

    def all_ranks(ok):
        flag = torch.tensor(int(ok), device="cuda")
        dist.all_reduce(flag, op=dist.ReduceOp.MIN)
        return bool(flag.item())

    def fits(nbytes):
        """Rank 0 holds the gathered tensors."""
        return all_ranks(rank != 0 or nbytes < 0.8 * _avail())

    def check_adam(t, op, ins, outs):
        w, dw = op.inputs
        output, = op.outputs
        states = t.args["states"]
        state_names = ("master", "m", "v")
        generated = "adam_step" in t.args
        inputs = tuple(f"{w}:{s}" if generated else s for s in state_names)
        outputs = tuple(f"{s}_out" for s in inputs) if generated else inputs
        master, m, v = (it.buf[states[s]] for s in inputs)
        step = it.adam_steps[w]
        updated = it.buf[outs[output]]
        # Allow space for the reference intermediates and the chunked norm check.
        nbytes = 10 * master.numel() * master.element_size()
        if not all_ranks(nbytes <= args.max_gib * 2 ** 30 and nbytes < 0.8 * _avail()):
            skipped["big"] += 1
            return base(t)

        expected = None
        try:
            grad = it._input(ins[dw], t.args.get("views", {}).get(dw, {}))
            expected = _adam_reference(grad, master, m, v, step, updated.dtype)
        except torch.OutOfMemoryError:
            pass
        if not all_ranks(expected is not None):
            skipped["ref_oom"] += 1
            expected = None
            torch.cuda.empty_cache()
            return base(t)

        base(t)
        names = (output, *(f"{w}:{s}_out" for s in state_names), f"{w}:step")
        actual = (updated, *(it.buf[states[s]] for s in outputs), step)
        rels = [_rel(value, ref) if value.numel() == ref.numel() else float("inf")
                for value, ref in zip(actual, expected)]
        errors = torch.tensor(rels, device="cuda", dtype=torch.float64)
        dist.reduce(errors, dst=0, op=dist.ReduceOp.MAX)
        if rank == 0:
            for name, rel in zip(names, errors.tolist()):
                ok = rel == 0 if name == names[-1] else rel < args.tol
                rows.append(dict(task=t.id, kind=t.kind, ops=[op.name], tensor=name, rel=rel, ok=ok))
                if args.verbose:
                    print(f"{t.kind:8s} {t.id:32s} {name:16s} rel {rel:.2e}", flush=True)

    def run_task(t):
        chunk = t.kind == "op_chunk"
        saved = None
        if chunk:
            first, last = chunks[t.args["op"]][0], chunks[t.args["op"]][-1]
            if t.id != first.id:
                saved = chunk_inputs.pop(t.args["op"], None) if t.id == last.id else None
                if saved is None:
                    return base(t)
            names, ins, _ = task_io(g, first, it.plan)
            _, _, outs = task_io(g, last, it.plan)
        else:
            if t.kind not in CHECKED_KINDS:
                return base(t)
            names, ins, outs = task_io(g, t, it.plan)
        ops = [g.op_by_name(n) for n in names]
        if not ops:
            return base(t)
        if any(op.phase == "opt" for op in ops) or "states" in t.args:
            if len(ops) == 1 and ops[0].spec.get("fn") == "adam":
                return check_adam(t, ops[0], ins, outs)
            skipped["opt"] += 1
            return base(t)
        missing_outputs = [tn for tn, b in outs.items() if b not in it.buf or tn not in g.tensors]
        if not outs or missing_outputs:
            error = f"outputs not bound by the task: {missing_outputs}" if outs else "task has no bound outputs"
            rows.append(dict(task=t.id, ops=names, error=error))
            return base(t)
        ins = {tn: b for tn, b in ins.items() if b in it.buf and tn in g.tensors}
        if saved is not None:
            sl, env = saved
        else:
            io = list(ins.items()) + list(outs.items())
            native = sum(gbytes(tn, it.buf[b].element_size()) for tn, b in io)
            sl = None
            if native > args.max_gib * 2 ** 30 or not fits(2 * native):
                x = slice_axis(g, ops)
                if x is not None:
                    # a whole number of the composite axis' leading part (run_op infers it from the operand's shape)
                    unit = 1
                    for p_ in (g.axes[x].parts or (x,))[1:]:
                        unit *= g.axes[p_].size
                    n = g.axes[x].size
                    k = n // unit
                    while k >= 1 and sl is None:
                        k //= 2
                        if k < 1:
                            break
                        frac = k * unit / n
                        nb = sum(gbytes(tn, it.buf[b].element_size()) * (frac if x in g.tensors[tn].axes else 1) for tn, b in io)
                        if nb <= args.max_gib * 2 ** 30 and fits(2 * nb):
                            sl = (x, 0, k * unit)
                if sl is None:
                    skipped["big"] += 1
                    return base(t)
                sliced[0] += 1
            torch.cuda.current_stream().synchronize()
            _device_barrier()
            env = {tn: gather(it, b, tn, sl, t.seg) for tn, b in ins.items()}  # before the task: it may write in place
        base(t)
        if chunk and t.id != last.id:
            chunk_inputs[t.args["op"]] = (sl, env)
            return
        torch.cuda.current_stream().synchronize()
        _device_barrier()                                              # multicast stores of peers have landed
        got = {tn: gather(it, b, tn, sl, t.seg) for tn, b in outs.items()}
        if any(isinstance(v, str) for v in list(env.values()) + list(got.values())):
            skipped["not_assembled"] += 1
            return
        if rank != 0:
            return
        cut = set() if sl is None else {tn for tn in list(env) + list(got) if sl[0] in g.tensors[tn].axes}
        for tn, v in env.items():                                     # the transfers into this task
            if tn in cut:
                continue                                              # (a slice: not comparable with full samples)
            if tn in seen:
                ref, src = seen[tn], "produced"
            elif tn in values:
                if 1.5 * gbytes(tn) > 0.8 * _avail():
                    skipped["seed_edge_big"] += 1                      # drawing the fp32 global value would not fit
                    continue
                ref, src = sample(values[tn].to(it.buf[ins[tn]].dtype)), "seeded"
            else:
                continue
            got_s = sample(v)
            if not got_s.is_floating_point():
                rel = float((got_s != ref).float().mean())
            else:
                rel = _rel(got_s, ref)
            rows.append(dict(task=t.id, kind="edge", ops=names, tensor=tn, src=src, rel=rel, ok=rel < args.tol))
            if args.verbose and rel >= args.tol:
                print(f"edge     {t.id:32s} {tn:16s} rel {rel:.2e} ({src})", flush=True)
        for tn, v in got.items():
            if tn in cut:
                seen.pop(tn, None)                                    # its consumers' edge rows have no full sample
            else:
                seen[tn] = sample(v)
        env0 = dict(env)                                              # the assembled operands, in the plan's dtypes
        gr = g if sl is None else sliced_graph(g, sl[0], sl[2] - sl[1])
        written = set()
        lib._REF[0] = True
        try:
            for op in ops:
                missing = [i for i in op.inputs if i not in env]
                if missing:
                    rows.append(dict(task=t.id, ops=names, error=f"inputs not held by the task: {missing}"))
                    return
                a_ = {i: env[i] for i in op.inputs}
                if sum(4 * v.numel() for v in a_.values()) < 0.4 * _avail():
                    a_ = {i: v.float() if v.is_floating_point() else v for i, v in a_.items()}   # fp32 when it fits
                else:
                    ref_lowp[0] += 1                                     # bf16 operands, the libraries' fp32 accumulation
                part = _reference_op(gr, op, a_)
                written.update(part)
                env.update(part)
                del a_, part
        except torch.OutOfMemoryError:                                 # the reference did not fit after all: not checked
            skipped["ref_oom"] += 1
            env = got = env0 = None
            torch.cuda.empty_cache()
            return
        except Exception as e:                                         # noqa: BLE001 (reported, the step goes on)
            rows.append(dict(task=t.id, ops=names, error=f"reference: {type(e).__name__}: {str(e)[:200]}"))
            return
        finally:
            lib._REF[0] = False
        res = {}
        for tn, v in got.items():
            if tn not in written:
                rows.append(dict(task=t.id, ops=names, tensor=tn, error="reference did not produce output"))
            elif env[tn].numel() != v.numel():
                rows.append(dict(task=t.id, ops=names, tensor=tn,
                                 error=f"output shape {tuple(v.shape)} differs from reference {tuple(env[tn].shape)}"))
            else:
                res[tn] = _rel(v, env[tn].reshape(v.shape))
        drift = {}
        if any(rel >= args.tol for rel in res.values()):
            # bf16 drift of the op itself: the same reference libraries on the same operands in the plan's dtypes.  A
            # bf16 library kernel (an attention backward's dQ over 16K keys) can be ~3% from fp32 alone; the gate is
            # max(tol, 2 x drift), as for whole models (runtime/harness.run)
            lib._REF[0] = True
            try:
                low = dict(env0)
                low_written = set()
                for op in ops:
                    part = _reference_op(gr, op, {i: low[i] for i in op.inputs})
                    low_written.update(part)
                    low.update(part)
                    del part
                for tn in res:
                    if tn in low_written:
                        drift[tn] = _rel(low[tn].reshape(got[tn].shape), env[tn].reshape(got[tn].shape))
                del low
            except Exception:                                          # noqa: BLE001 (no drift: the plain gate)
                low = None
                torch.cuda.empty_cache()
            finally:
                lib._REF[0] = False
        for tn, rel in res.items():
            tol = max(args.tol, 2.0 * drift.get(tn, 0.0))
            row = dict(task=t.id, kind=t.kind, ops=names, tensor=tn, rel=rel, ok=rel < tol)
            if sl is not None and tn in cut:
                row["slice"] = list(sl)
            if tn in drift:
                row.update(bf16_drift=drift[tn], tol=tol)
            rows.append(row)
            if args.verbose:
                print(f"{t.kind:8s} {t.id:32s} {tn:16s} rel {rel:.2e}" + (f" drift {drift[tn]:.2e}" if tn in drift else ""),
                      flush=True)
        del env, env0, got

    it.run_task = run_task
    it.step()
    torch.cuda.synchronize()
    exit_code = 0
    if rank == 0:
        bad = [r for r in rows if not r.get("ok", False)]
        opr = [r for r in rows if "rel" in r and r["kind"] != "edge"]
        edg = [r for r in rows if r.get("kind") == "edge"]
        nchk = len(opr)
        worst = max((r["rel"] for r in opr), default=0.0)
        print(f"checked {nchk} outputs of {len({r['task'] for r in opr})} tasks; worst rel {worst:.3e}; "
              f"{len(edg)} transfers, worst rel {max((r['rel'] for r in edg), default=0.0):.3e}; "
              f"{len(bad)} failed or errored (tol max({args.tol}, 2 x the op's bf16 drift)); not checked {skipped}; "
              f"bf16-operand references {ref_lowp[0]}; drift-gated {sum(1 for r in opr if 'bf16_drift' in r)}; "
              f"sliced tasks {sliced[0]}",
              flush=True)
        for r in sorted(bad, key=lambda r: -r.get("rel", 1e9))[:20]:
            print("  FAIL", json.dumps(r)[:300], flush=True)
        if args.out:
            with open(args.out, "a") as f:
                f.write(json.dumps(dict(plan=os.path.basename(args.plan), checked=nchk, worst=worst, n_bad=len(bad),
                                        skipped=skipped, ref_lowp=ref_lowp[0], sliced=sliced[0], rows=rows)) + "\n")
        exit_code = int(bool(bad) or nchk == 0)
        print("FAIL" if exit_code else "PASS", flush=True)
    status = torch.tensor(exit_code, dtype=torch.int32, device="cuda")
    dist.broadcast(status, src=0)
    os._exit(int(status.item()))


if __name__ == "__main__":
    main()
