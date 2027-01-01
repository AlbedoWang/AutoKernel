# AutoKernel

AutoKernel compiles a PyTorch layer into a distributed execution plan. Given a model, input shapes and a device mesh, it searches for a way to split computation, place tensors and schedule communication. The included machine descriptions and library measurements target H100 GPUs.

You can trace, search and check a schedule on a CPU host. Running the selected plan and checking its numerical results require GPUs.

## Getting started

Use a full Git checkout on Linux with Python 3.10 or newer. Run the commands below from the repository root in an isolated Python environment. The layer examples use PyTorch and Transformers. A full search requires a Gurobi license large enough for the resulting model.

```bash
python -m pip install -e '.[solver,test]' transformers
python -m examples.e2e --help
python -m pytest -q tests/compiler/test_mesh.py
```

The mesh tests trace the full DeepSeek-V3 decode and Llama training workloads and check their input and output placements. They use the shipped machine tables and do not launch a distributed job.

## Search for a plan

For a DeepSeek-V3 decode layer on eight devices, choose a new output directory and run

```bash
export AK_MACHINE=h100x8 PYTHONHASHSEED=0 HF_HUB_OFFLINE=1
python -m examples.e2e results/decode --case deepseek_v3_decode --mesh 8 --search-only
```

The driver constructs a fresh graph, searches it, reloads the selected plan and checks its schedule. `search.log` records the inputs, table hashes, solver output and elapsed time through plan selection. A successful check leaves `winner.json` with the block program, task graph and cost report. Training also writes the traced region to `case.pkl.gz`.

| `--case` | Default workload | Input |
| --- | --- | --- |
| `llama_prefill` | Llama 3 8B decoder layer | One sequence of 32,768 tokens |
| `deepseek_v3_prefill` | DeepSeek-V3 dense layer with multi-head latent attention | One sequence of 32,768 tokens |
| `deepseek_v3_decode` | DeepSeek-V3 decode step with KV cache | Batch of 8, cache length 8,192 |
| `llama_layer_train` | Llama 3 70B forward and backward through four blocks | One sequence of 16,384 tokens |

The default case is `llama_layer_train`. The four-block example excludes embeddings, loss and optimizer updates. See the [example guide](examples/README.md) for complete training steps, LoRA, chunked prefill and sliding-window attention.

Single-host search meshes are `2`, `4`, `8`, `2x4` and `4x2`. Use `--search-only` for the two-host `2x8` mesh and follow the example guide for distributed launch.

## Replay on GPUs

For the decode plan above, use a host with eight visible H100s, a CUDA-enabled PyTorch build, Triton and the attention libraries needed by the selected plan. The export supplies the model's rotary tables and reference inputs. Keep the workload, mesh and checkout consistent with the search.

```bash
python -m pip install -e '.[solver,gpu]' transformers
python -m baselines.export results/decode/rotary.pt --case deepseek_v3_decode --seq 8192
python -m torch.distributed.run --standalone --nproc-per-node=8 \
    -m examples.execute results/decode/results.jsonl results/decode/winner.json \
    --rotary results/decode/rotary.pt
```

Inspect the numerical checks in `results.jsonl` before interpreting replay timings. Only load trusted exports and pickles. Regenerate plans with this checkout if they use numbered workload names or previous Python module paths.

## Run the training example

The direct training driver needs eight H100s, FlashAttention-3 and TorchTitan with asynchronous tensor parallelism. Generate the rotary tables in a new directory, then launch the combined search and replay from the checkout root.

```bash
root=$PWD
mkdir -p results/training-inputs
(cd results/training-inputs && PYTHONPATH="$root${PYTHONPATH:+:$PYTHONPATH}" python "$root/examples/llama3/70b/rotary.py")
python -m examples.e2e results/training --case llama_layer_train --mesh 8 \
    --rotary results/training-inputs/rotary.pt
```

This driver checks the TorchTitan and AutoKernel stacks against the same inputs. Use the [training scripts](examples/llama3/70b/README.md) for other device counts or LoRA.

## How it works

1. The [workload registry](workloads/registry.py) builds a PyTorch module. The [ATen importer](autokernel/compiler/aten.py) translates its trace into a graph with named tensor axes. A [region](autokernel/compiler/frontend.py) specifies the boundary layouts and any gradient-to-parameter pairings.
2. The [compiler](autokernel/compiler/pipeline.py) explores block mappings and tensor placements on the requested mesh. In training it schedules the repeated forward and backward regions together.
3. [Lowering](autokernel/compiler/lower.py) turns a block program into compute, move and merge tasks. The [cost model](autokernel/compiler/cost.py) prices candidates using the machine description and measured library operations. The [checker](autokernel/compiler/check.py) validates the selected schedule.
4. The [runtime](autokernel/runtime/) binds buffers and communication, then executes a layer or a repeated stack on the GPUs.

## Repository layout

Only [`autokernel/`](autokernel/) ships in the Python package. It contains the compiler, graph and search infrastructure, cost model, code generator, runtime and machine data.

| Source directory | Purpose |
| --- | --- |
| [`workloads/`](workloads/) | Model builders, dimensions, input contracts and workload registry |
| [`baselines/`](baselines/) | Reference exports, native implementations and upstream revisions |
| [`examples/`](examples/) | Search and replay drivers, workload variants and full training steps |
| [`tools/`](tools/) | Whole-model commands, hardware calibration and verification |
| [`tests/`](tests/) | CPU, compiler, system and GPU regression suites |

## License

AutoKernel is licensed under the [Apache License, Version 2.0](LICENSE).

The bundled [NVIDIA CUTLASS headers](autokernel/codegen/rt/fmha88/) retain their BSD-3-Clause license. See [third-party notices](THIRD_PARTY_NOTICES) for the copyright notice and terms.
