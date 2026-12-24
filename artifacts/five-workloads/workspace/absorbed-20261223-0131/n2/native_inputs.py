"""Multi-layer training path of the H100 anchor. Validation is outside measured replays."""
import copy
import math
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



def _log(*args):
    if not dist.get_rank():
        print(*args, flush=True)


def _inputs(case, path, count, directory):
    g = case.traced
    table = torch.load(path, mmap=True, weights_only=True)
    names = {w: g.meta["torch"]["sources"][w][1].removeprefix("layer.layer.") for w in case.params if w in g.meta["torch"]["sources"]}
    layers = []
    rank = dist.get_rank()
    for seed in range(count):
        vals={w:source(f"base-model.layers.{seed}.{name}").reshape([g.axes[a].size for a in g.tensors[w].axes])
              for w,name in names.items()}
        vals.update(g.meta["torch"]["consts"])
        for t in ("cos","sin"):
            vals[t]=table[t].to(torch.bfloat16).reshape([g.axes[a].size for a in g.tensors[t].axes])
        vals["X0"]=boundary("X0")
        vals["dX1"]=boundary("dX4")
        layers.append(vals)
        digests = {k: hashlib.sha256(v.contiguous().reshape(-1).view(torch.uint8).numpy()).hexdigest()
                   for k, v in vals.items()}
        all_ranks = [None] * dist.get_world_size()
        dist.all_gather_object(all_ranks, digests)
        if any(d != digests for d in all_ranks):
            raise ValueError("different rank inputs")
        _log("sha256", seed, digests)
    dist.barrier()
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
    """One owner per layer keeps the independent full-size reference and checks that layer's outputs."""
    def __init__(self, case, values):
        g = case.traced
        self.values = values
        self.i = dist.get_rank()
        self.fwd, self.joint = copy.copy(g), copy.copy(g)
        self.fwd.ops = [o for o in g.ops if o.phase == "fwd"]
        self.joint.ops = [o for o in g.ops if o.phase != "opt"]
        grads = {o.inputs[0]: o.inputs[1] for o in g.ops if o.phase == "opt"}
        self.names = {"X1": "X1", "dX0": "dX0", **{w: grads[w] for w in case.paired.values()}}
        self.stacks = {}
        self.saved = {}
        xs = {}
        for dt in (torch.float32, torch.bfloat16):
            x = values[0]["X0"].to("cuda", dt)
            dy = values[0]["dX1"].to("cuda", dt)
            for j, layer in enumerate(values):
                if self.i == j % 2:
                    xs[j] = x.cpu()
                    result = lib._reference(self.fwd, dict(layer, X0=x), dt, "cuda", {"X1"})
                    x = result.pop("X1").contiguous()
                dist.broadcast(x, j % 2)
            for j in reversed(range(len(values))):
                if self.i == j % 2:
                    self.stacks[j,dt] = self.reference(j, xs[j], dy, dt)
                    dy = self.stacks[j,dt]["dX0"].cuda()
                dist.broadcast(dy, j % 2)
            _log("continuous reference ready", dt, torch.cuda.max_memory_allocated())

    def reference(self, i, x, dy, dtype):
        values = dict(self.values[i], X0=x, dX1=dy)
        out = lib._reference(self.joint, values, dtype, "cuda", set(self.names.values()))
        return {t: out[name].contiguous().cpu() for t, name in self.names.items()}

    def check(self, label, phase, read):
        reports = {}
        for i in range(len(self.values)):
            result = read(i)
            if i % 2 != self.i:
                del result
                continue
            got = {k: v.detach().contiguous().cpu() for k,v in result.items()}
            del result
            if got:
                if any(v.dtype != torch.bfloat16 for v in got.values()):
                    raise ValueError("wrong gradient precision")
                if phase == "eager":
                    self.saved[i] = got
                if phase == "common":
                    for name in ("X0", "dX1"):
                        if not torch.equal(got[name].view(-1), self.saved[i][name].view(-1)):
                            raise ValueError(("different common input", name, i))
                local_ref = self.reference(i, got["X0"], got["dX1"], torch.float32)
                report = {}
                for k in self.names:
                    v = got[k].cuda()
                    fp32 = self.stacks[i,torch.float32][k].cuda().view_as(v)
                    bf16 = self.stacks[i,torch.bfloat16][k].cuda().view_as(v)
                    expected = local_ref[k].cuda().view_as(v)
                    prior = self.saved[i][k].cuda().view_as(v) if phase != "eager" else v
                    if not torch.count_nonzero(expected):
                        if torch.count_nonzero(v):
                            raise ValueError(("nonzero against zero",k))
                        local = 0.
                    else:
                        local = rel_error(v, expected)
                    report[k] = dict(local=local, stack=rel_error(v, fp32),
                                     propagated=rel_error(expected, fp32), bf16ref=rel_error(bf16, fp32),
                                     bf16=rel_error(v, bf16), replay=rel_error(v, prior))
            reports[i] = report
        owners = [None] * dist.get_world_size()
        dist.all_gather_object(owners, reports)
        rows = [owners[j % dist.get_world_size()][j] for j in range(len(self.values))]
        _log("check", label, phase, json.dumps(rows))
        if any(not (r["local"] <= .025 and r["replay"] <= .025) for row in rows for r in row.values()):
            raise ValueError((label, phase, "reference or replay disagreement"))
        for row in rows:
            for r in row.values():
                if abs(r["stack"] - r["propagated"]) > r["local"] * (1 + r["propagated"]) + 1e-6:
                    raise ValueError("unexplained error relative to continuous FP32")
        torch.cuda.empty_cache()
        return rows



def source(name):
    return torch.load(Path("../tt-raw")/(name+".pt"),mmap=True,weights_only=True)

def boundary(key):
    return torch.cat([source(f"{key}-{r}") for r in range(8)])

def check_native(cs,values,names):
    check=_Check(cs,values)
    def read(i):
        if dist.get_rank()!=i:
            return {}
        row={w:source(f"grad-model.layers.{i}.{k}") for w,k in names.items()}
        row.update(X0=boundary(f"X{i}"),dX1=boundary(f"dX{i+1}"),X1=boundary(f"X{i+1}"),dX0=boundary(f"dX{i}"))
        return row
    check.check("native","eager",read)
