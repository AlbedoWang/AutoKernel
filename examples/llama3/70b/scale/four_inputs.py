import math
import os
from autokernel.runtime import harness
import hashlib
import torch
import torch.distributed as dist
from native_inputs import _log


def _inputs(case, path, count, directory):
    g = case.traced
    table = torch.load(path, mmap=True, weights_only=True)
    names = {w: g.meta["torch"]["sources"][w][1].removeprefix("layer.layer.") for w in case.params if w in g.meta["torch"]["sources"]}
    layers = []
    # Generate each resident state once per batch. All ranks on this host mmap the same immutable inputs.
    authors = range(int(os.environ["LOCAL_RANK"]), count, int(os.environ["LOCAL_WORLD_SIZE"]))
    for rank in authors:
        vals = harness.seeded_values(g, seed=rank)
        if any(name.endswith(".lora_a.weight") for name in names.values()):
            gen = torch.Generator().manual_seed(count + rank)
            for w, name in names.items():
                if name.endswith(".lora_a.weight"):
                    torch.nn.init.kaiming_uniform_(vals[w], a=math.sqrt(5), generator=gen)
                elif name.endswith(".lora_b.weight"):
                    torch.nn.init.zeros_(vals[w])
            # Apply TT's Llama 3 initializers to the seven logical HF projections.
            # One author rank per layer, so rank is also the zero-based layer index.
            from torchtitan.models import llama3
            # The GraphTrainer revision keeps the same initializers in llama3.__init__.
            flavors = getattr(llama3, "flavors", llama3)
            gen = torch.Generator().manual_seed(2*count + rank)
            base = {name: vals[w] for w, name in names.items() if not name.endswith((".lora_a.weight", ".lora_b.weight"))}
            for name in ("input_layernorm.weight", "post_attention_layernorm.weight"):
                flavors._NORM_INIT["weight"](base.pop(name))
            residual = flavors._depth_init(rank)["weight"]
            linear = flavors._LINEAR_INIT["weight"]
            for name in ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj",
                         "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj"):
                init = residual if name in ("self_attn.o_proj", "mlp.down_proj") else linear
                init(base.pop(name + ".weight"), generator=gen)
            if base:
                raise ValueError(("unrecognized frozen Llama weights", tuple(base)))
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
    for rank in authors:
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
