"""GraphTrainer adapter for the two-node AutoParallel benchmarks."""
import json
import os
import time
from pathlib import Path

import torch
import torch.distributed as dist


def cp_mesh():
    local = int(os.environ["LOCAL_WORLD_SIZE"])
    world = dist.get_world_size()
    if local == world:
        return None
    return dist.device_mesh.init_device_mesh(
        "cuda", (world // local, local), mesh_dim_names=("cp", "tp")
    )


def _mapped_attention(cfg, mesh, *, masked=False):
    """GraphTrainer's BLNH Ulysses local_map with the workload's attention mask."""
    from autoparallel import context_parallel_attention_placements
    from autoparallel.collectives import all_to_all, local_map
    from torchtitan.distributed.context_parallel.api import _ulysses_attention
    from torch.distributed.tensor import Replicate

    cp, tp = mesh.size(0), mesh.size(1)
    kv = cfg.num_key_value_heads // tp
    if cfg.num_key_value_heads % tp or cfg.num_attention_heads % (tp * cp) or (
        kv % cp and cp % kv
    ):
        raise ValueError("Incompatible Q/KV head counts for Ulysses CP and TP")
    copies = max(1, cp // kv)
    window = getattr(cfg, "sliding_window", None)
    scale = getattr(cfg, "qk_head_dim", None) or cfg.head_dim
    scale = scale ** -0.5
    layout = context_parallel_attention_placements(mesh)

    def attend(q, k, v, mask=None):
        if window is not None:
            from torch.nn.attention.varlen import varlen_attn

            length = q.size(1)
            cu = torch.arange(q.size(0) + 1, device=q.device, dtype=torch.int32) * length
            out = varlen_attn(
                q.flatten(0, 1), k.flatten(0, 1), v.flatten(0, 1),
                cu, cu, length, length, scale=scale,
                window_size=(window - 1, 0), enable_gqa=True,
            )
            return out.view_as(q)
        return torch.nn.functional.scaled_dot_product_attention(
            q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2),
            attn_mask=mask, is_causal=mask is None, scale=scale,
            enable_gqa=q.size(2) != k.size(2),
        ).transpose(1, 2)

    def exchange(x):
        return all_to_all(x, None, None, "cp")

    def ulysses(q, k, v, mask=None):
        # Same local KV expansion as TorchTitan UlyssesInnerAttention.
        if copies > 1:
            k = k.repeat_interleave(copies, dim=2)
            v = v.repeat_interleave(copies, dim=2)
        return _ulysses_attention(attend, q, k, v, exchange, cp, mask=mask)

    placements = layout.in_placements
    if masked:
        placements += ((Replicate(), Replicate()),)
    mapped = local_map(
        ulysses, device_mesh=mesh, redistribute_inputs=True,
        in_placements=placements, out_placements=layout.out_placements,
    )

    return mapped, scale


def attention(cfg, mesh):
    from transformers import AttentionInterface

    mapped, scale = _mapped_attention(cfg, mesh)

    def forward(module, query, key, value, attention_mask, scaling, **kwargs):
        if scaling != scale or kwargs.get("dropout", 0.0) != 0 or attention_mask is not None:
            raise ValueError("Expected unpadded, dropout-free attention at the model scale")
        return mapped(query.transpose(1, 2), key.transpose(1, 2), value.transpose(1, 2)), None

    AttentionInterface.register("graph_trainer_cp", forward)
    cfg._attn_implementation = "graph_trainer_cp"


class MaskedAttention(torch.nn.Module):
    """Preserve the exported SDPA mask across the sequence-to-head exchange."""

    def __init__(self, cfg, mesh):
        super().__init__()
        self.mapped, self.scale = _mapped_attention(cfg, mesh, masked=True)

    def forward(self, query, key, value, attn_mask, *, scale):
        if scale != self.scale or attn_mask.shape[-2:] != (query.size(2), key.size(2)):
            raise ValueError("Unexpected cached attention scale or mask shape")
        out = self.mapped(query.transpose(1, 2), key.transpose(1, 2), value.transpose(1, 2), attn_mask)
        return out.transpose(1, 2)


def _compile_config():
    from torchtitan.experiments.graph_trainer.configs import GraphTrainerCompileConfig

    return GraphTrainerCompileConfig(enable=True, mode="aot_fx_trace", enable_autoparallel=True)


def place(model, inputs, mesh, dest, input_layouts, output_layouts, *, policy=None, replay=False):
    from torchtitan.experiments.graph_trainer.autoparallel_api import AutoParallelGraph

    config = _compile_config()
    start = time.perf_counter()
    rank = dist.get_rank()
    if not rank:
        print("GraphTrainer", mesh, config, flush=True)
    frozen_params = [name for name, p in model.named_parameters() if model.training and not p.requires_grad]
    # Localize backward views directly. Static DTensor stride inference is
    # ambiguous when TP leaves a single KV head per rank.
    with AutoParallelGraph(
        model, inputs, mesh, mp_policy=policy, solver=config.autoparallel_solver,
        dynamic=model.training,
    ) as ap:
        matrices = sum(p.numel() for p in model.parameters() if p.ndim >= 2)
        vectors = sum(p.numel() for p in model.parameters() if p.ndim < 2)
        ap.add_parameter_memory_constraint(high=(matrices / mesh.size() + vectors) / (matrices + vectors))
        ap.add_input_constraints(input_layouts)
        ap.add_output_constraints(output_layouts)
        traced = time.perf_counter()
        frozen = dest / "placement.json"
        payload = [None]
        if not rank:
            print("trace", traced - start, input_layouts, output_layouts, flush=True)
            (dest / "trace.txt").write_text(ap.gm.code)
            if not replay:
                if frozen.exists():
                    raise FileExistsError(frozen)
                solution = ap.optimize_placement(verbose=True)
                ap.sharding_optimizer.save_placements(str(frozen))
                (dest / "solve.json").write_text(json.dumps(ap.sharding_optimizer.get_json(), default=str))
            payload[0] = frozen.read_text()
        with torch._subclasses.fake_tensor.unset_fake_temporarily():
            dist.broadcast_object_list(payload, src=0)
        if rank or replay:
            saved = dest / f"placement-{rank}.json"
            saved.write_text(payload[0])
            solution = ap.sharding_optimizer.load_placements(str(saved))
        solved = time.perf_counter()
        if not rank:
            print("placement frozen", solved - start, flush=True)
        module = ap.apply_placement_for_fx_module(
            solution, compile_config=config, manages_context_parallel_input=False,
        )
        applied = time.perf_counter()
        if not rank:
            (dest / "parallel.py").write_text(ap.parallel_gm.code)
    # AP wraps shards in new Parameters whose default requires_grad is True.
    for name in frozen_params:
        module.get_parameter(name).requires_grad_(False)
    times = dict(trace_s=traced-start, solve_s=solved-traced, apply_s=applied-solved)
    if not rank:
        print("applied", times, flush=True)
    return module.train(model.training), times


def compile_step(module, inputs, dy=None):
    from torchtitan.experiments.graph_trainer.autoparallel_api import (
        _autoparallel_inductor_configs, autoparallel_mesh,
    )
    from torchtitan.experiments.graph_trainer.common_utils import accumulate_param_grads_
    from torchtitan.experiments.graph_trainer.make_fx_tracer import minimal_fx_tracer, run_traced
    from torchtitan.experiments.graph_trainer.passes import (
        apply_graph_passes, canonicalize_graph_pass, deduplicate_fsdp_unshard_chains_pass,
        eliminate_dead_code_pass, final_inductor_compile_passes, hint_all_to_all_split_sizes_pass,
    )

    def train(*args):
        xs = args if dy is None else args[:-1]
        out = module(*xs)
        targets = [x for x in xs if x.requires_grad]
        targets.extend(p for p in module.parameters() if p.requires_grad)
        grads = torch.autograd.grad(out, targets, grad_outputs=None if dy is None else args[-1])
        return out, grads

    config = _compile_config()
    args = inputs if dy is None else (*inputs, dy)
    fn = train if module.training else module.forward
    traced = minimal_fx_tracer(fn, module=module)(*args)
    if not dist.get_rank():
        Path("graph-trainer.py").write_text(traced.gm.code)
        print("GraphTrainer make_fx complete", flush=True)
    options = _autoparallel_inductor_configs(autoparallel_mesh(module), synchronize_world_buckets=True)
    if module.training:
        from torch._inductor.fx_passes.bucketing import deduplicate_wait_tensors

        # Inductor normally deduplicates waits after the AP bucketer, which
        # needs each collective to have a single wait when building buckets.
        options["post_grad_custom_post_pass"] = (
            deduplicate_wait_tensors, options["post_grad_custom_post_pass"],
        )
    # The benchmarks own graph capture and keep activation rematerialization off.
    passes = [
        eliminate_dead_code_pass, canonicalize_graph_pass, deduplicate_fsdp_unshard_chains_pass,
        hint_all_to_all_split_sizes_pass,
        *final_inductor_compile_passes(config, full_inductor_configs=options),
    ]
    traced.gm = apply_graph_passes(traced.gm, traced.example_inputs, passes, compile_config=config)
    run = run_traced(traced, module=module)
    if not module.training:
        return run
    targets = [x for x in inputs if x.requires_grad]
    targets.extend(p for p in module.parameters() if p.requires_grad)

    def step():
        for target in targets:
            target.grad = None
        out, grads = run(*args)
        accumulate_param_grads_(targets, grads)
        return out

    return step
