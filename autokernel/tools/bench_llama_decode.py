"""Measure the same resident-KV-to-hidden Llama decode step on AutoKernel and vLLM."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.distributed as dist


def benchmark(step, poison_slots, slots, stream, iters, samples):
    """One timer for both arms. Poison the active slots before checks to prove they are overwritten."""
    from autokernel.runtime.harness import time_graph

    with torch.cuda.stream(stream):
        poison_slots()
        dist.barrier()
        eager = step().clone()
        expected = [row.clone() for row in slots()]
        torch.cuda.synchronize()
        dist.barrier()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            output = step()
        poison_slots()
        torch.cuda.synchronize()
        dist.barrier()
        graph.replay()
        torch.cuda.synchronize()

        bad = not bool(torch.isfinite(eager).all()) or not torch.equal(eager, output)
        actual = slots()
        bad |= len(actual) != len(expected)
        for before, after in zip(expected, actual):
            bad |= not bool(torch.isfinite(before).all())
            bad |= not torch.equal(before, after)
        failure = torch.tensor(int(bad), dtype=torch.int32, device=eager.device)
        dist.all_reduce(failure, op=dist.ReduceOp.MAX)
        if failure.item():
            raise RuntimeError("decode replay failed the hidden-state or updated K/V check")
        timing = None
        if samples:
            raw = []
            timing = time_graph(SimpleNamespace(plan=SimpleNamespace(pred_us=0), replay=graph.replay),
                                n_replays=iters, trials=samples, warm=3, samples=raw)
            timing["samples_ms"] = raw
    return output, timing


def write_result(path, implementation, shape, hidden, timing, **extra):
    from autokernel.runtime.harness import time_graph

    if dist.get_rank():
        return
    record = dict(implementation=implementation, shape=shape, history="zeros",
                  boundary="resident_history_to_hidden_and_kv_update",
                  hidden_shape=list(hidden.shape), dtype=str(hidden.dtype), timing=timing,
                  torch=str(torch.__version__), cuda=torch.version.cuda,
                  gpus=[str(torch.cuda.get_device_properties(i).uuid) for i in range(torch.cuda.device_count())],
                  timer_sha256=hashlib.sha256(Path(time_graph.__code__.co_filename).read_bytes()).hexdigest(),
                  **extra)
    Path(path).write_text(json.dumps(record, indent=2) + "\n")


def auto(args):
    from autokernel.runtime.harness import LazyValues
    from autokernel.runtime.interp import Interpreter
    from autokernel.runtime.lower import assemble
    from autokernel.search.export import plan_from_json
    from autokernel.workloads.registry import workload

    raw = Path(args.plan).read_bytes()
    plan_data = json.loads(raw)
    desc = plan_data["workload"]
    ends = desc.get("ends") or {}
    if desc.get("kind") != "torch" or desc.get("model") != "llama_decode" or not ends.get("head") or not ends.get("tail"):
        raise ValueError("a whole-model Llama decode plan (traced, head and tail: embedding to final hidden state) "
                         "is required")
    from autokernel.workloads.llama_torch import CONFIG
    config = dict(CONFIG, **(desc.get("config") or {}))
    context = config["max_position_embeddings"]
    g, _ = workload(desc, numerics_version=plan_data["numerics_version"])
    rank, world = int(os.environ["RANK"]), int(os.environ["WORLD_SIZE"])
    device = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
    torch.cuda.set_device(device)
    dist.init_process_group("nccl", device_id=device)
    try:
        assignment = plan_from_json(plan_data)
        plan = assemble(g, assignment, plan_data["pred_us"])
        it = Interpreter(g, plan, rank, world, LazyValues(g, seed=0, device=device), assignment, device=device)
        # the new token at the last cache position: attention over the whole history (vLLM's decode=B*1@context)
        it.buf["I:positions"].fill_(context - 1)
        checks = {c["tensor"]: c["buffer"] for c in plan.checks}
        hidden = it.buf[checks["Xf"]]
        caches = []
        for layer in range(desc["L"]):
            for kind in ("Kc", "Vc"):
                cache = it.buf[checks[f"{kind}_{layer}"]]
                if cache.data_ptr() != it.buf[f"I:{kind}before_{layer}"].data_ptr():
                    raise RuntimeError("the updated KV must alias its resident history")
                caches.append(cache)            # (b, kv heads, positions, d): the traced cache layout

        def poison_slots():
            for cache in caches:
                cache[:, :, context - 1].fill_(float("nan"))

        def step():
            it.step()
            return hidden

        output, timing = benchmark(step, poison_slots, lambda: [cache[:, :, context - 1] for cache in caches],
                                   it.sm, args.iters, args.samples)
        if it.symm is not None and it.symm.check_err():
            raise RuntimeError("AutoKernel reported a synchronized execution error")
        heads, kv = config["num_attention_heads"], config["num_key_value_heads"]
        shape = dict(b=desc["batch"], k=context, e=config["hidden_size"], g=kv, s=heads // kv,
                     d=config["hidden_size"] // heads, f=config["intermediate_size"], voc=config["vocab_size"])
        if tuple(output.shape) != (shape["b"], shape["e"]) or output.dtype != torch.bfloat16:
            raise RuntimeError("the AutoKernel plan delivers a different hidden-state boundary")
        write_result(args.out, "autokernel", dict(L=desc["L"], **shape), output, timing,
                     plan_sha256=hashlib.sha256(raw).hexdigest(), plan_id=plan.plan_id)
    finally:
        dist.destroy_process_group()


def vllm(args):
    import numpy as np
    from vllm.benchmarks.forward.batch import build_batch
    from vllm.benchmarks.forward.capture import ForwardBench
    from vllm.benchmarks.forward.kv_init import touched_kv_views, zero_kv_blocks
    from vllm.benchmarks.forward.main import _make_engine_args, _setup_env
    from vllm.benchmarks.forward.shapes import parse_case
    from vllm.config import set_current_vllm_config
    from vllm.distributed.parallel_state import graph_capture
    from vllm.forward_context import get_forward_context

    case, = (parse_case(name) for name in args.case)
    lengths = {r.kv_len for r in case.requests}
    if len(lengths) != 1 or any(r.query_len != 1 or r.num_draft_tokens for r in case.requests):
        raise ValueError("the benchmark expects equal-length single-token decode requests")
    if args.kv_len_jitter or not args.output_json or args.dtype != "bfloat16":
        raise ValueError("the benchmark requires exact lengths, BF16 and an output JSON path")
    _setup_env()
    from vllm import LLM

    llm = LLM.from_engine_args(_make_engine_args(args, [case]))
    runner = llm.llm_engine.model_executor.driver_worker.worker.model_runner
    cfg = runner.kv_cache_config
    groups = [group for groups in runner.attn_groups for group in groups]
    static = runner.vllm_config.compilation_config.static_forward_context
    config = runner.model_config.hf_config
    if config.model_type != "llama" or runner.parallel_config.decode_context_parallel_size != 1:
        raise ValueError("the vLLM arm requires a Llama checkpoint on the TP-only mesh")
    caches = {name: static[name].kv_cache for group in groups for name in group.layer_names}
    if len(caches) != config.num_hidden_layers:
        raise ValueError("expected a separate KV cache for every Llama layer")
    dim = runner.model_config.get_head_size()

    class DecodeBench(ForwardBench):
        def _make_forward(self, inputs):
            forward = super()._make_forward(inputs)
            self.slots = get_forward_context().slot_mapping
            return forward

        def _capture_and_time(self):
            bindings = []
            for name, cache in caches.items():
                slot = self.slots[name].long()
                if (cache.ndim != 4 or cache.shape[-1] != 2 * dim or cache.dtype != torch.bfloat16
                        or slot.numel() != len(case.requests) or bool((slot < 0).any())):
                    raise ValueError("expected the stock FlashAttention Llama KV layout and one slot per request")
                bindings.append((cache, slot // cache.shape[2], slot % cache.shape[2]))

            def poison_slots():
                for cache, block, offset in bindings:
                    cache[block, :, offset, :] = float("nan")

            def rows():
                updated = []
                for cache, block, offset in bindings:
                    value = cache[block, :, offset, :]
                    updated.extend(value.split(dim, dim=-1))
                return updated

            with graph_capture(self.device) as context:
                output, timing = benchmark(self._run_model, poison_slots, rows, context.stream, self.iters, self.samples)
            self.result["timing"] = timing
            self.hidden = output
            return output

    with set_current_vllm_config(runner.vllm_config):
        rng = np.random.default_rng([args.seed, runner.dp_rank])
        batch = build_batch(case, cfg.kv_cache_groups, cfg.num_blocks, config.vocab_size, rng, 1)
        zero_kv_blocks(caches, groups, batch, cfg.num_blocks)
        views = touched_kv_views(caches, groups, batch, cfg.num_blocks, 1)
        bench = DecodeBench(runner, batch, args.iters, args.samples, views, case.name, include_drafter=False)
        # Retain only output metadata beyond the benchmark's captured replay.
        stats = bench.run()
        runner.execute_model(batch.finish())
    shape = dict(L=config.num_hidden_layers, b=len(case.requests), k=lengths.pop(),
                 e=config.hidden_size, g=config.num_key_value_heads,
                 s=config.num_attention_heads // config.num_key_value_heads, d=dim, f=config.intermediate_size,
                 voc=config.vocab_size)
    hidden = bench.hidden
    if tuple(hidden.shape) != (shape["b"], shape["e"]) or hidden.dtype != torch.bfloat16:
        raise RuntimeError("vLLM delivered a different hidden-state boundary")
    write_result(args.output_json, "vllm", shape, hidden, stats["timing"], model=args.model)


def main():
    from autokernel.runtime.nccl_env import configure_nccl

    configure_nccl()
    if len(sys.argv) < 2:
        raise SystemExit("expected an auto or vllm benchmark arm")
    arm = sys.argv[1]
    if arm == "auto":
        parser = argparse.ArgumentParser(description=__doc__)
        parser.add_argument("--plan", required=True)
        parser.add_argument("--out", required=True)
        parser.add_argument("--iters", type=int, default=20)
        parser.add_argument("--samples", type=int, default=7)
    elif arm == "vllm":
        from vllm.benchmarks.forward.main import add_cli_args
        from vllm.utils.argparse_utils import FlexibleArgumentParser

        parser = FlexibleArgumentParser(description=__doc__)
        add_cli_args(parser)
        parser.set_defaults(iters=20, samples=7)
    else:
        raise SystemExit("expected an auto or vllm benchmark arm")
    args = parser.parse_args(sys.argv[2:])
    if args.iters < 1 or args.samples < 0:
        parser.error("iters must be positive and samples must be nonnegative")
    with torch.inference_mode():
        (auto if arm == "auto" else vllm)(args)


if __name__ == "__main__":
    main()
