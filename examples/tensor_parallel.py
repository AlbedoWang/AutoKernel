"""Plain tensor parallelism for the benchmark HF layers. Tokens stay replicated."""
from functools import partial

import torch
import torch.distributed as dist
from megatron.core.tensor_parallel.mappings import (
    all_gather_last_dim_from_tensor_parallel_region,
    copy_to_tensor_model_parallel_region,
    reduce_from_tensor_model_parallel_region,
)


def _copy_input(module, inputs, output):
    return copy_to_tensor_model_parallel_region(output, group=dist.group.WORLD)


def _sum_output(module, inputs, output):
    return reduce_from_tensor_model_parallel_region(output, group=dist.group.WORLD)


def _gather_output(group, module, inputs, output):
    return all_gather_last_dim_from_tensor_parallel_region(output, group=group)


def _sum_gradient(gradient):
    return reduce_from_tensor_model_parallel_region(gradient.contiguous(), group=dist.group.WORLD)


class _Embedding(torch.nn.Module):
    def __init__(self, weight):
        super().__init__()
        self.weight = weight
        self.start = dist.get_rank() * weight.size(0)

    def forward(self, tokens):
        ids = tokens - self.start
        outside = (ids < 0) | (ids >= self.weight.size(0))
        local = torch.nn.functional.embedding(ids.masked_fill(outside, 0), self.weight)
        local = local.masked_fill(outside.unsqueeze(-1), 0)
        return reduce_from_tensor_model_parallel_region(local, group=dist.group.WORLD)


def parallelize(model, config, state):
    """Load the local weights into a meta module. Return the split axes for gradient checks."""
    world, rank = dist.get_world_size(), dist.get_rank()
    heads, kv = config.num_attention_heads, config.num_key_value_heads
    if heads % kv or (world > kv and world % kv) or (world <= kv and kv % world):
        raise ValueError((heads, kv, world))
    # For TP > KV heads, each group owns one KV head. Shard the projection
    # rows, then gather activations inside that group (reduce-scatter in backward).
    group = None
    if world > kv:
        width = world // kv
        for start in range(0, world, width):
            pg = dist.new_group(list(range(start, start + width)))
            if start <= rank < start + width:
                group = pg
    q0, q1 = rank * heads // world, (rank + 1) * heads // world
    if q0 == q1:
        raise ValueError("TP degree exceeds the number of query heads")
    row = {"o_proj", "down_proj"}
    column = {"q_proj", "k_proj", "v_proj", "gate_proj", "up_proj", "q_a_proj",
              "kv_a_proj_with_mqa", "q_b_proj", "kv_b_proj", "embed_tokens", "lm_head"}
    axes = {}
    params = dict(model.named_parameters())
    if params.keys() != state.keys():
        raise ValueError(params.keys() ^ state.keys())
    for name, param in params.items():
        path, field = name.rsplit(".", 1)
        assert field == "weight"
        value = state[name].reshape(param.shape)
        parts = path.split(".")
        adapter = parts[-1] in ("lora_a", "lora_b")
        proj = parts[-2] if adapter else parts[-1]
        dim = None
        if param.ndim == 2:
            if proj in row:
                dim = None if parts[-1] == "lora_b" else 1
            elif proj in column:
                dim = None if parts[-1] == "lora_a" else 0
            else:
                raise ValueError(name)
        if dim is not None:
            if proj in ("q_proj", "o_proj"):
                head_size, remainder = divmod(value.size(dim), heads)
                assert not remainder
                value = value.narrow(dim, q0 * head_size, (q1 - q0) * head_size)
            else:
                assert value.size(dim) % world == 0
                value = value.chunk(world, dim)[rank]
        axes[name] = dim
        local = torch.nn.Parameter(value.contiguous().to("cuda", param.dtype), param.requires_grad)
        if adapter and dim is None and local.requires_grad:
            local.register_hook(_sum_gradient)
        model.get_submodule(path).weight = local
    if hasattr(model, "lm_head"):
        model.model.embed_tokens = _Embedding(model.model.embed_tokens.weight)
        if config.tie_word_embeddings:
            model.lm_head.weight = model.model.embed_tokens.weight
    for path, module in model.named_modules():
        name = path.split(".")[-1]
        if name == "self_attn" and group is not None:
            module.num_key_value_groups = q1 - q0
        if name in ("input_layernorm", "post_attention_layernorm", "norm") and model.training:
            # One dX all-reduce for the whole fan-out, including LoRA.
            module.register_forward_hook(_copy_input)
        if name in row:
            module.register_forward_hook(_sum_output)
        if name in ("k_proj", "v_proj") and group is not None:
            module.register_forward_hook(partial(_gather_output, group))
        if name in ("q_a_proj", "kv_a_proj_with_mqa"):
            module.register_forward_hook(partial(_gather_output, dist.group.WORLD))
    print("TP", rank, world, "Q heads", q0, q1, "KV group", world // kv if group else 1,
          "local parameters", sum(p.numel() for p in model.parameters()), flush=True)
    return axes


def full_gradient(param, axis):
    if axis is None:
        return param.grad
    pieces = [torch.empty_like(param.grad) for _ in range(dist.get_world_size())]
    dist.all_gather(pieces, param.grad.contiguous())
    return torch.cat(pieces, dim=axis)
