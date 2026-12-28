# Llama full-step scaling

| Model | GPUs | Layers | Search and execution | Expert TorchTitan recipes |
| --- | --- | --- | --- | --- |
| 1B | 2 | 16 | 1b/training | TP2, AsyncTP2 |
| 3B | 4 | 28 | 3b/training | TP4, AsyncTP4 |
| 8B | 8 | 32 | 8b/training | TP8, AsyncTP8 |
| 8B | 2 × 8 | 32 | 8b/training, scripts ending in 16 | TP8 × CP2, reshard after forward disabled |

Each point runs the entire model with B1, S16384, two adjacent C4 windows, loss,
backward and Adam. The last two points hold model size fixed. Keep the same H100s
and environment for all systems at a point. Retain every TT recipe's log.

Start in a separate empty directory per point. Set `exp` to the absolute path of
this checkout's `experiments` and `runs` to the project archive's `runs` directory
on pro6000. Use the [pinned kit](../../../../artifacts/five-workloads/README.md)
CPU and GPU environments. Transfer fresh workspaces between hosts when needed.
Activate the GPU environment before any evaluation. Scripts install no packages.

## 1B and 3B

Use the 1B block or the 3B block in a fresh workspace. Archive
`compare-five-eef3978-20261222-1750/scale16-20261223-0448` supplies each model's
drivers, source and calibration tables. Input digests check regenerated data.

```bash
case_dir=$exp/llama3/1b/training
bash "$case_dir/prepare.sh" "$runs"
(cd scale16-20261223-0448/n2 && bash run8.sh)
# On the GPU host
bash "$case_dir/eval.sh"
```

```bash
case_dir=$exp/llama3/3b/training
bash "$case_dir/prepare.sh" "$runs"
(cd scale16-20261223-0448/n4 && bash run8.sh)
# On the GPU host
bash "$case_dir/eval.sh"
```

The historical `eight` directory name is shared. Each driver checks the actual
layer count. AP solves during benchmark startup and verifies that same placement.
Search logs and the freeze manifest are in `scale16-20261223-0448/n{2,4}/eight/`.
Timing logs are `logs/s16-{2,4}-A-{ak,ap,tp,async}.log`.

## 8B on one node

The existing `search.sh` and `execute.sh` remain AK-only. Use the full comparison
kit for all three systems. The source snapshot requires the pinned Git commit.

```bash
case_dir=$exp/llama3/8b/training
bash "$case_dir/../../../../artifacts/five-workloads/prepare.sh"
base=$runs/compare-five-eef3978-20261222-1750
cp -R "$base"/{ap,titan} .
cp "$base"/eight/{data.json,tokenizer.json} eight/
(cd cpu && bash run8.sh)
cp cpu/eight/{full8.json,case.pkl.gz,full_graph.pkl.gz,ends.json,training-plan.json.gz,exterior.pkl.gz,frozen.sha256} eight/accumulated/
cp cpu/eight/case.pkl.gz eight/verify/
# On the GPU host
bash eight-data.sh
(source env.sh && python tt_export.py)
bash tt_shard.sh
(source env.sh && python tt_data.py)
bash "$case_dir/eval.sh"
```

AP independently solves for verification and timing. Its runner compares both
trace and graph dumps. See `cpu/eight/run.log` and `logs/timing-A-{ak,ap,tp,async}.log`.

## 8B on two nodes

Use the source tarball from `rdma-p2p-standalone-20261227` on pro6000 and the GPU
drivers from `rdma-8b-p2p-20261227/benchmark8/gpu`. P2P is enabled in search.
The solver chooses the communication per group. Only the new freeze is executed.

```bash
case_dir=$exp/llama3/8b/training
bash "$case_dir/prepare16.sh" "$runs"
bash spatial.sh 8b >8b/build.log 2>&1 && bash finish.sh 8b >8b/finish.log 2>&1
```

Copy the entire completed workspace to separate local disks on two EFA hosts.
Use their private IPs. Start the two commands concurrently, one per host.

```bash
# Node 0
bash "$case_dir/eval16.sh" 0 "$ip0" "$ip1"
# Node 1
bash "$case_dir/eval16.sh" 1 "$ip0" "$ip0"
```

See `8b/finish.log`, `exterior/8b/frozen.sha256`, `gpu/record/eight-{on,tt,ap}.log`
and `gpu/nccl-*` on each host. AP solves on rank 0 on a 2 × 8 mesh and broadcasts
its placement for this run. Both AK and AP verify before their timings. The
staged verifier applies CP input and replica checks to AK's executor. Both
paths check finite loss, gradient replay, synchronization and Adam. Allow space
for per-rank verification tensors. The AP path has no confirmed two-node result.

## Reading results

Inspect each `.exit`, verification log and loss alongside timing. Single-node
scripts retain diagnostic timing logs when a separate numerical check fails and
return nonzero. Earlier runs include failed replay or reference checks. Timing
alone cannot establish numerical parity. AK and AP use CUDA graph replay.
TorchTitan records events around its training engine. Compare the full step and
keep forward/backward and optimizer splits separate. Check the logged input,
optimizer and timing boundaries before drawing comparative conclusions.
