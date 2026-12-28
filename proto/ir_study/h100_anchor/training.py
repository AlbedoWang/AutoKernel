"""Multi-layer training path of the H100 anchor. Validation is outside measured replays."""
import copy
import hashlib
import json
import os
from pathlib import Path
from dataclasses import replace

import torch
import torch.distributed as dist

from autokernel.runtime import harness, lib
from autokernel.runtime.sync import Symm
from proto.ir_study.common.cost import Blocks
from proto.ir_study.h100_anchor.execute import _Timed, capture, rel_error
from proto.ir_study.h100_anchor.plans import load
from proto.ir_study.h100_anchor.stack import Stack
from proto.ir_study.h100_anchor.native_baselines import titan


def _log(*args):
    if not dist.get_rank():
        print(*args, flush=True)


def _inputs(case, path, count, directory):
    g = case.traced
    table = torch.load(path, mmap=True, weights_only=True)
    names = {w: g.meta["torch"]["sources"][w][1].removeprefix("layer.layer.") for w in case.params}
    layers = []
    # Generate each resident state once per batch. All ranks on this host mmap the same immutable inputs.
    rank = dist.get_rank()
    if rank < count:
        vals = harness.seeded_values(g, seed=rank)
        vals.update(g.meta["torch"]["consts"])
        for t in ("cos", "sin"):
            vals[t] = table[t][:vals[t].shape[0]].view_as(vals[t])
        vals = {k: v.bfloat16() if v.is_floating_point() else v for k, v in vals.items()}
        torch.save(vals, directory / f"input{rank}.pt")
    dist.barrier()
    for seed in range(count):
        vals = torch.load(directory / f"input{seed}.pt", weights_only=True, mmap=True)
        layers.append(vals)
        digests = {k: hashlib.sha256(v.contiguous().reshape(-1).view(torch.uint8).numpy()).hexdigest()
                   for k, v in vals.items()}
        all_ranks = [None] * dist.get_world_size()
        dist.all_gather_object(all_ranks, digests)
        if any(d != digests for d in all_ranks):
            raise ValueError("different rank inputs")
        _log("sha256", seed, digests)
    dist.barrier()
    if rank < count:
        (directory / f"input{rank}.pt").unlink()
    first = layers[0]
    for layer in layers[1:]:
        for t in ("cos", "sin"):
            if not torch.equal(layer[t], first[t]):
                raise ValueError("inconsistent shared rotary input")
            layer[t] = first[t]
    export = dict(model="llama_prefill", config=table["config"], seq=case.g.axes[case.sharded].size,
                  layers=[{names[k]: v[k] for k in names} for v in layers],
                  x=first["X0"], dX1=first["dX1"], cos=first["cos"], sin=first["sin"])
    return layers, names, export


def _full(x):
    if hasattr(x, "to_local"):
        x = x.to_local()
    if x.dtype != torch.bfloat16:
        raise ValueError(x.dtype)
    out = x.new_empty((dist.get_world_size() * x.shape[0], *x.shape[1:]))
    dist.all_gather_into_tensor(out, x.contiguous())
    return out


class _Check:
    """One rank per layer keeps the independent full-size reference and checks that layer's outputs."""
    def __init__(self, case, values):
        g = case.traced
        self.values = values
        self.i = dist.get_rank()
        self.fwd, self.joint = copy.copy(g), copy.copy(g)
        self.fwd.ops = [o for o in g.ops if o.phase == "fwd"]
        self.joint.ops = [o for o in g.ops if o.phase != "opt"]
        grads = {o.inputs[0]: o.inputs[1] for o in g.ops if o.phase == "opt"}
        self.names = {"X1": "X1", "dX0": "dX0", **{w: grads[w] for w in case.params}}
        self.stacks = {}
        for dt in (torch.float32, torch.bfloat16):
            x = values[0]["X0"].to("cuda", dt)
            dy = values[0]["dX1"].to("cuda", dt)
            for j, layer in enumerate(values):
                if self.i == j:
                    self.x = x.cpu()
                    result = lib._reference(self.fwd, dict(layer, X0=x), dt, "cuda", {"X1"})
                    x = result.pop("X1").contiguous()
                dist.broadcast(x, j)
            for j in reversed(range(len(values))):
                if self.i == j:
                    self.stacks[dt] = self.reference(self.x, dy, dt)
                    dy = self.stacks[dt]["dX0"].cuda()
                dist.broadcast(dy, j)
            _log("continuous reference ready", dt, torch.cuda.max_memory_allocated())

    def reference(self, x, dy, dtype):
        values = dict(self.values[self.i], X0=x, dX1=dy)
        out = lib._reference(self.joint, values, dtype, "cuda", set(self.names.values()))
        return {t: out[name].contiguous().cpu() for t, name in self.names.items()}

    def check(self, label, phase, read):
        i = self.i
        got = {}
        for j in range(len(self.values)):
            result = read(j)
            if i == j:
                got = {k: v.detach().contiguous().cpu() for k, v in result.items()}
            del result
        report = None
        if got:
            if any(v.dtype != torch.bfloat16 for v in got.values()):
                raise ValueError("wrong gradient precision")
            if phase == "eager":
                self.saved = got
            if phase == "common":
                for name in ("X0", "dX1"):
                    if not torch.equal(got[name].view(-1), self.saved[name].view(-1)):
                        raise ValueError(("different common input", name, i))
            local_ref = self.reference(got["X0"], got["dX1"], torch.float32)
            report = {}
            for k in self.names:
                v = got[k].cuda()
                fp32 = self.stacks[torch.float32][k].cuda().view_as(v)
                bf16 = self.stacks[torch.bfloat16][k].cuda().view_as(v)
                expected = local_ref[k].cuda().view_as(v)
                prior = self.saved[k].cuda().view_as(v) if phase != "eager" else v
                report[k] = dict(local=rel_error(v, expected), stack=rel_error(v, fp32),
                                 propagated=rel_error(expected, fp32), bf16ref=rel_error(bf16, fp32),
                                 bf16=rel_error(v, bf16), replay=rel_error(v, prior))
        rows = [None] * dist.get_world_size()
        dist.all_gather_object(rows, report)
        rows = rows[:len(self.values)]
        _log("check", label, phase, json.dumps(rows))
        if any(not (r["local"] <= .025 and r["replay"] <= .025) for row in rows for r in row.values()):
            raise ValueError((label, phase, "reference or replay disagreement"))
        for row in rows:
            for r in row.values():
                if abs(r["stack"] - r["propagated"]) > r["local"] * (1 + r["propagated"]) + 1e-6:
                    raise ValueError("unexplained error relative to continuous FP32")
        torch.cuda.empty_cache()
        return rows


def _build_stack(cs, values, symm, path):
    """Bind one frozen repeated-layer graph, including any derived parameters."""
    from autokernel.price.machine import load as machine
    from autokernel.runtime.expression import DefinedValues
    from proto.ir_study.common.topology import remote

    world = dist.get_world_size()
    if cs.g.mesh.world != world:
        raise ValueError("training launch and case have different rank counts")
    plan, schedule, _ = load(path)
    cs = replace(cs, params=tuple(w for w in cs.params if w in plan.inputs))
    for layer in values:
        defined = DefinedValues(cs.g, layer, "cpu")
        layer.update({k: defined[k] for k in cs.params if k not in layer})
    ex = Stack(cs, plan, schedule, Blocks(cs, *machine("h100x8")), dist.get_rank(), world)
    if remote(range(world)):
        arenas = ex.storage_pool(symm, len(values))
    else:
        size = max(ex.L.size.values())
        arenas = [symm.tensor((size,), torch.uint8) for _ in values]
    ex.build_stack(values, symm, arenas)
    return ex


def _native(export, names, cp, tp, asynchronous, explicit, symm, contexts):
    with torch.enable_grad():
        step, xs, dys, weights, meta, hooks = titan._training_stack(export, cp, tp, asynchronous, explicit, symm, contexts)
    _log("native", meta)
    def read(i):
        dw = weights(i, True)
        if set(dw) != set(names.values()):
            raise ValueError(dw.keys())
        return dict(X0=_full(xs[i-1]) if i else export["x"], X1=_full(xs[i]),
                    dX1=_full(dys[i+1]), dX0=_full(dys[i]), **{k: dw[n] for k, n in names.items()})
    return step, read, meta


def _profile(rows, trials):
    # Only the unmeasured eager reference has markers. Match activity to the unmodified captured graphs.
    events = []
    def marker(tag):
        with torch.cuda.nvtx.range("ready " + tag):
            events.append(torch.cuda.current_stream().record_event())

    torch.cuda.synchronize()
    dist.barrier()
    torch.cuda.cudart().cudaProfilerStart()
    for row, _, step, _, reset, _ in rows:
        if reset:
            reset()
        torch.cuda.synchronize()
        dist.barrier()
        with torch.cuda.nvtx.range("plain " + row["name"]):
            step(marker)
            torch.cuda.synchronize()
    for trial in range(trials):
        for row, gr, _, _, reset, _ in (rows if trial % 2 == 0 else reversed(rows)):
            if reset and len({id(x[4]) for x in rows if x[4]}) > 1:
                reset()
            torch.cuda.synchronize()
            dist.barrier()
            with torch.cuda.nvtx.range(f"replay {trial} {row['name']}"):
                gr.replay()
                torch.cuda.synchronize()
    dist.barrier()
    torch.cuda.cudart().cudaProfilerStop()


def run(args, cs, mesh, machine, tab):
    if args.no_check or not args.rotary or dist.get_world_size() != 8:
        raise ValueError("training requires rotary inputs and 8 ranks with checks enabled")
    consts = cs.traced.meta["torch"]["consts"]
    cs = replace(cs, params=tuple(t for t in cs.params if t not in consts),
                 inputs=cs.inputs + tuple(t for t in cs.params if t in consts))
    if set(cs.params) != set(cs.paired.values()):
        raise ValueError("training weight mapping")
    values, names, export = _inputs(cs, args.rotary, 4, Path(args.out).parent)
    check = _Check(cs, values)
    symm = Symm()
    blocks = Blocks(cs, machine, tab)
    rank, world = dist.get_rank(), dist.get_world_size()
    rows = []
    cases = [(p, *load(p)) for p in args.plans]
    executors = [Stack(cs,plan,s1,blocks,rank,world) for _,plan,s1,_ in cases]
    size = max(max(ex.L.size.values()) for ex in executors)
    _log("arena bytes per layer", size)

    def prepare(label, step, read, meta, reset=None):
        row = dict(name=label, info=meta, samples_ms=[])
        _log("prepare", label)
        for _ in range(3):
            step()
        row["eager"] = check.check(label, "eager", read)
        if reset:
            reset()
        gr = capture(step)
        for _ in range(3):
            gr.replay()
        torch.cuda.synchronize()
        row["graph"] = check.check(label, "graph", read)
        if symm.check_err():
            raise ValueError("synchronization failure")
        if rank == 0:
            with open(args.out+".check", "a") as f:
                print(json.dumps(row), file=f)
        rows.append((row, gr, step, read, reset, check.saved if rank < len(values) else None))
        _log("validated", label, torch.cuda.max_memory_allocated())

    contexts = {}
    for label, cp, tp, asynchronous, explicit in (('async8', 1, 8, True, False),):
        prepare(label, *_native(export, names, cp, tp, asynchronous, explicit, symm, contexts))
    arenas = [symm.tensor((size,), torch.uint8) for _ in values]
    for ex, (_, plan, s1, record) in zip(executors, cases, strict=True):
        if (plan.case, tuple(map(tuple, plan.mesh))) != (cs.name, mesh):
            raise ValueError("plan case or mesh mismatch")
        ex.build_stack(values, symm, arenas)
        name = record["name"]
        for previous, _, _, _, _, sample in rows[:1]:
            check.saved = sample
            ex.check_inputs(sample, values)
            check.check(name + "/" + previous["name"], "common", ex.layer_outputs)
            ex.reset_stack(values)
        info = dict(arena=size, slots=len(ex.scratch), layout=len(ex.matrix_orders),
                    fetches=list(map(len,ex.fetch_phase)))
        def reset(ex=ex):
            ex.reset_stack(values)
        prepare(name, ex.stack, ex.layer_outputs, info, reset)
    for trial in range(args.trials):
        for row, gr, _, _, reset, _ in (rows if trial % 2 == 0 else reversed(rows)):
            if reset and len(executors) > 1:
                reset()
            harness.time_graph(_Timed(gr, 0), n_replays=args.replays, trials=1, warm=3, samples=row["samples_ms"])
    for row, gr, _, read, reset, saved in rows:
        if reset:
            reset()
        gr.replay()
        torch.cuda.synchronize()
        check.saved = saved
        row["post"] = check.check(row["name"], "post", read)
        if symm.check_err():
            raise ValueError("synchronization failure")
        if rank == 0:
            print(row["name"], row["samples_ms"], flush=True)
            with open(args.out, "a") as f:
                print(json.dumps(row), file=f)
    if args.profile:
        _profile(rows, args.trials)
        if symm.check_err():
            raise ValueError("profile synchronization failure")
    dist.barrier()
    os._exit(0)
