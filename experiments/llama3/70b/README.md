# Llama 3 70B · four blocks

Use [training/eval.sh](training/eval.sh) for dense training or [lora/eval.sh](lora/eval.sh) for the frozen base with seven independent rank-8, alpha-16 adapters per block (Q, K, V, O, gate, up, down). Each arm measures B1 × 16,384, BF16, FA3, four connected forward and backward blocks including input and trainable weight gradients. Embedding, head, optimizer and data loading are outside the measurement.

## Fresh CPU plan

Use the [experiment environment](../../README.md) with Gurobi and the [pinned upstream sources](../../../artifacts/five-workloads/workspace/upstream.sh). From a Linux checkout, set `work` to a fresh absolute path outside the checkout for one task and scale. `archive` denotes the project's `archive/runs` on pro6000.

```bash
set -e
exp=$(realpath experiments)
drivers=$exp/llama3/70b
kit=$exp/../artifacts/five-workloads
task=training                       # or lora
upstream=$archive/compare-five-eef3978-20261222-1750
export PYTHONPATH="$upstream/titan${PYTHONPATH:+:$PYTHONPATH}"
mkdir "$work"
```

**2 or 4 GPUs.** Use the pinned comparison kit's matching mesh, trace and solver. Keep the trace and search timestamps together.

```bash
n=2                                 # or 4
name=four
if [[ $task == lora ]]; then name=lora; fi
(cd "$work" && bash "$kit/prepare.sh")
study=$work/absorbed-20261223-0131
run=$study/n$n/$name
(cd "$study/n$n"
 source ./env.sh "$name/metered"
 cd ..
 date -u +%s.%N
 "$py" trace.py) >"$run/trace.log" 2>&1
(cd "$study" && bash search.sh "$n" "$name") >"$run/search.log" 2>&1
(cd "$run" && sha256sum case.pkl.gz winner.json >frozen.sha256)
```

**8 GPUs.** Use the current checkout and existing single-host search.

```bash
run=$work
(cd "$run" && bash "$drivers/$task/search.sh")
```

**16 GPUs.** Unpack the standalone, P2P-enabled CPU source on pro6000. The archive includes its CPU activation scripts and measured EFA profiles. The solver decides whether the winner uses P2P.

```bash
source_run=$archive/rdma-p2p-standalone-20261227
(cd "$source_run" && sha256sum -c provenance/source.sha256)
tar -xzf "$source_run/provenance/source.tar.gz" -C "$work"
run=$work/70b/$task
(cd "$work" && bash spatial.sh "70b/$task") >"$run/build.log" 2>&1
(cd "$work" && bash finish.sh 70b "$task") >"$run/finish.log" 2>&1
```

## Same-allocation GPU comparison

Copy the complete run to each host's local disk. For 16 GPUs copy the full `70b` directory so checksums can cover the sibling runtime and activation files. Use the same GPU environment and pinned upstream sources on each host. Set `run` and `drivers` to their paths on that host. Under `$run/inputs/`, stage the source directories `titan/`, `ap/` and any Python overlays in `deps/`. Dense training also needs `tt-raw/` from `$archive/experiments-current-20261226/inputs/dense/`. This export stores weights and eight file shards each for X0 and dX4. Every scale reassembles these same inputs. LoRA generates identical seeded values on each host.

Run one arm at a time in order `ak`, `tt`, `ap` on the same idle cards. For 16 GPUs launch the same arm concurrently on both hosts with `NODE_RANK` 0 or 1, a common `MASTER_ADDR` and `MASTER_PORT`, and each host's `NCCL_SOCKET_IFNAME`. Verify EFA in the NCCL logs. Keep each host's run directory private.

```bash
engine=ak
(cd "$run" && bash "$drivers/$task/eval.sh" "$engine")
```

AK replays the frozen winner. TorchTitan runs TP with sequence parallelism, AsyncTP for single-host dense, or TP8 × CP2 with no forward resharding on two hosts. The LoRA overlay preserves independent adapters in TorchTitan. Meta AutoParallel solves a fresh placement on a mesh spanning all ranks and saves it under `eval/ap/layers/`.

Require zero `eval/{ak,tt,ap}.exit` on every host and matching per-layer `sha256` lines in rank-zero logs before comparison. Keep the reference and replay checks. Summarize `eval/{ak,tt,ap}.log` from node 0 with [evaluate.py](../../evaluate.py). Each `samples_ms` series uses 12 groups of eight CUDA graph replays after warmup. AK and TT collect `ready_ms` in a separate replay. Keep historical TT runs with fused adapters or different gradient boundaries separate. The unified launchers still need GPU validation, especially 16-rank AP placement and single-host TT LoRA.
