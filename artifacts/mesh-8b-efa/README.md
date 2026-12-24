# Llama 3 8B full training step on two EFA nodes

Use this kit for the December 24, 2026 run named `train04` / `full4`.
It covers all 32 layers, embedding, the output head, cross-entropy, backward and Adam.
The [timings](results/matched-full4.md), [per-step records](results/steps-fourth.md),
[checks](results/checks-full4.log) and [profile tables](results/cross-fourth.md) are separate from the run inputs.

| Setting | Value |
|---|---|
| Hardware | Two 8×H100 80 GB nodes, NVSwitch within a host and EFA between hosts. Ranks 0–7 and 8–15. |
| Data | B1, S16384, two adjacent C4 next-token windows, initialization seed 0 |
| Precision | BF16 compute and gradient reduction, FP32 optimizer state, FA3, no activation checkpointing |
| Update | Adam, LR 0.001, betas (0.9, 0.95), epsilon 1e-8, zero weight decay, no clipping or warmup. Native TorchTitan uses AdamW with zero decay. |
| Layout | Every parameter sharded, each large matrix evenly split 16 ways. Small vectors may repeat on another dimension. |
| Input boundary | Whole window before preprocessing. CP2 selects contiguous halves of 8192 tokens and labels shared within TP8. Each decoder layer receives 1024 positions per rank. |
| Systems | AutoKernel CUDA Graph, native TorchTitan TP8 and AsyncTP8 with Ulysses CP2. The separate default AutoParallel attempt has no completed step. |

## Read the saved measurements without GPUs

Start at the root of a full checkout. The records archive has no executable pickles.
Use a separate directory for reading results. Keep it out of the search workspace.

```bash
kit="$PWD/artifacts/mesh-8b-efa"
(cd "$kit/results" && sha256sum -c records.sha256)
mkdir read-8b
(
  cd read-8b
  tar -xzf "$kit/results/records.tar.gz"
  w="$kit/workspace"
  python3 "$w/input-audit.py"
  python3 "$w/summary-refs.py" full4
  python3 "$w/matched-summary.py" full4 A-ak A-tp A-async B-async B-tp B-ak \
    >timing.md 2>loss.log
  cmp timing.md "$kit/results/matched-full4.md"
  cmp loss.log "$kit/results/matched-full4-loss.log"
  python3 "$w/step-summary.py"
  python3 "$w/trace-stats/cross-fourth.py"
  python3 "$w/trace-stats/regions-fourth.py"
)
```

`train04/` in the archive contains the measured decoder, exterior and complete JSON plans,
the original freeze manifest, solver logs and layout checks. `node0/` and `node1/` contain
selected log lines with the original per-rank CUDA Event samples, losses, input checks,
FA3 profile summaries and EFA sample series. The records also include the AP placement and solve output.
GPU identifiers are consistently pseudonymized. NCCL files are extracts of provider and
GDRDMA lines. Full network checks run on the original logs when running the experiment.
The complete Nsight databases, third-party sources, datasets, generated weights,
activation snapshots, binary search intermediates and environments are excluded.

## 1. Create a fresh controller workspace

Use Linux with Bash, Git, GNU patch, coreutils, flock, curl, rsync and Python 3.
Put two SSH aliases `ak-efa0` and `ak-efa1` in the controller's SSH configuration.
Set the user, host and key there. Both hosts need separate home directories, passwordless
SSH from the controller and a private network accessible to all ranks. Use fresh remote
directories `$HOME/ak-efa-env` and `$HOME/ak-8b-run`. Start every controller block below
in the run directory after this setup.

```bash
set -euo pipefail
kit="$PWD/artifacts/mesh-8b-efa"
mkdir run-8b && cd run-8b
bash "$kit/prepare.sh"
read -rp 'Private IPv4 address of ak-efa0: ' master
sed -i "s/MASTER_PRIVATE_IP/$master/g" \
  profile/run.sh extended/large/run.sh timing/*.sh flash/tt-profile.sh \
  trace/trace-eight.sh gpu4/run-eight.sh ap/run-eight.sh
```

[prepare.sh](prepare.sh) extracts the files in `overlays/paths.txt` from
`5b6733381c5c8fc0413304ebc5e183b31c48c8b7`. Fetch the parent history first if using
a shallow checkout. It applies the archived search changes and the 18 added library
measurements, and creates the GPU source in `setup/src`. It never reads `results/`.
The controller uses `source4` for search. The remote directories are created from
the working copies in this run. The wrapper scripts use SSH aliases and serial
stage order in place of the original host addresses and tmux signals.

## 2. Install the GPU environment and prepare both machines

The run used Ubuntu with system Python 3.12, driver 620.70.10, CUDA 13.2, Torch
2.15.0+cu132, NCCL 2.30.7, cuDNN 9.26.0.51, Transformers 5.22.2, Nsight Systems,
Libfabric and AWS OFI NCCL. Check the CUDA and EFA paths and change the control
interface `enp71s0` in `base/env.sh` to the local interface if needed.
Provision enough space in shared memory on both hosts for the two-step reference
snapshots. The scripts use the same scratch directory for a given run label.
Do not run two copies on the same allocation.

Fetch the pinned framework snapshots. Supply the original Llama 3 tokenizer using
`TOKENIZER_JSON`. The data file is in the TorchTitan archive. The two input hashes
are recorded in [data.sha256](workspace/setup/eight/data.sha256).

```bash
tt=d517bb37168456950619f2b8c302a3447721f6e6
ap=2bac0ef59652abf5204f3b72502398bff7ffcb54
curl -fLsS "https://codeload.github.com/pytorch/torchtitan/tar.gz/$tt" -o setup/titan.tgz
curl -fLsS "https://codeload.github.com/meta-pytorch/autoparallel/tar.gz/$ap" -o base/ap.tgz
(cd setup && sha256sum -c titan.sha256)
mkdir base/ap
tar -xzf base/ap.tgz --strip-components=1 -C base/ap
tar -xOf setup/titan.tgz "torchtitan-$tt/tests/assets/c4_test/data.json" >setup/eight/data.json
cp "${TOKENIZER_JSON:?set TOKENIZER_JSON to the Llama 3 tokenizer file}" setup/eight/tokenizer.json
(cd setup/eight && head -2 data.sha256 | sha256sum -c -)
for host in ak-efa0 ak-efa1; do
  ssh "$host" 'mkdir ak-efa-env ak-8b-run'
  rsync -az base/ "$host:ak-efa-env/"
done
```

Run the following block once on **each GPU host**. The FA3 build pins the Hopper
source revision and build switches in [fa-build.sh](workspace/base/fa-build.sh).

```bash
set -euo pipefail
cd "$HOME/ak-efa-env"
bash setup.sh
source base-env.sh
uv venv --python /usr/bin/python3 extra
echo "$site" >extra/lib/python3.12/site-packages/base.pth
uv pip install --python extra/bin/python --no-deps -r requirements.txt
python -m pip install --no-build-isolation --no-deps -v transformer_engine_torch==2.21.0
ln -s "$HOME/ak-8b-run/src" src
```

Back on the controller, initialize the inputs and the native HF checkpoint. The launch
helper starts both workers in the background. The following waits for the two exit
files and checks the generated input manifests.

```bash
bash both.sh setup prepare prepare.sh
for host in ak-efa0 ak-efa1; do
  ssh "$host" 'cd ak-8b-run && while ! test -s prepare.exit; do sleep 5; done
               test "$(cat prepare.exit)" = 0'
  rsync -az timing/ flash/ "$host:ak-8b-run/"
done
bash fetch.sh
cmp node0/eight/actual.sha256 node1/eight/actual.sha256
ssh ak-efa0 'cd ak-8b-run && bash flash-configs.sh'
```

## 3. Calibrate EFA before search

Use the same allocation for profiling and training. Run both ranks of each section
together. The first pass covers powers of two up to 4 GiB. The second adds 8 GiB.
Each launch measures AG, RS, AR, A2A and rotation for all 2×1, 2×2, 2×4 and 2×8
subgroups. AG counts the gathered output, RS the input, AR the in-place tensor,
A2A the logical input including the diagonal, and rotation the actual send bytes.

```bash
for phase in profile large; do
  src=profile
  if [[ $phase == large ]]; then src=extended/large; fi
  for rank in 0 1; do
    host=ak-efa$rank
    rsync -az "$src/" "$host:ak-8b-run/$phase/"
    ssh "$host" "cd ak-8b-run/$phase && bash run.sh $rank >run.log 2>&1" &
    workers[$rank]=$!
  done
  wait "${workers[0]}"
  wait "${workers[1]}"
  for rank in 0 1; do
    mkdir -p "node$rank/$phase"
    rsync -az "ak-efa$rank:ak-8b-run/$phase/run.log" "node$rank/$phase/"
  done
  rsync -az "ak-efa0:ak-8b-run/$phase/efa.jsonl" "node0/$phase/"
done
table=proto/ir_study/common/efa.jsonl
cat node0/{profile,large}/efa.jsonl >"source4/$table"
test "$(wc -l <"source4/$table")" -eq 630
cp "source4/$table" "setup/src/$table"
for host in ak-efa0 ak-efa1; do
  rsync -az "source4/$table" "$host:ak-8b-run/src/$table"
done
```

For a search-only reproduction with the original measurements, skip GPU setup and
calibration. The workspace already has the [measured EFA table](calibration/efa.jsonl).
A new hardware run needs the profile logs for the allocation check.

## 4. Search and freeze on the controller

Activate a CPU environment with Python 3.11.14, Torch 2.15.0+cpu, Transformers 5.22.2,
NumPy 2.4.6 and gurobipy 13.0.3 with a working license. Keep other AutoKernel
checkouts out of `PYTHONPATH`. The recorded run used 192 solver threads, up to 48
candidate scoring processes and a 120-second joint solve. Run solves serially.

```bash
bash train04/search.sh >train04/search.log 2>&1
bash train04/finish.sh >train04/finish.log 2>&1
bash train04/inspect.sh >train04/inspect.log 2>&1
(cd train04 && sha256sum -c frozen.sha256)
```

The search starts at the model graph. It builds the repeated decoder program and
the full graph, solves the exterior, binds all layers and prepares the replay.
To match the recorded staging, `finish.sh` applies `train04/replay.patch` after
`compose.py` and before `prepare.py`. The original run applied that change after
the first preparation failed. This kit skips the failed invocation. Start with a
fresh workspace for every new solve. Retain `train04/inspect.exit` and the six files
in `train04/frozen.sha256` from that same run.

## 5. Check and measure the complete step

Run on the controller with the same two nodes. Keep the allocation free of other GPU
work until both orders finish. The two TorchTitan recipes call the upstream
`torchtitan.train` entry point with `--module flash_time` and `--config eight_tp`
or `--config eight_async`. [flash_cases.py](workspace/flash/flash_cases.py)
selects `FLASH_ATTENTION` through the public configuration. TorchTitan uses native
varlen attention. AutoKernel uses fixed-length FA3 with deterministic backward.

```bash
bash loaded.sh >logs/loaded.log 2>&1
bash inputs-tt.sh >logs/inputs-tt.log 2>&1
python3 input-audit.py >input-audit.log
bash flash-profile.sh >logs/flash-profile.log 2>&1
bash fourth-batch.sh >logs/fourth-batch.log 2>&1
cat matched-full4.md
python3 step-summary.py >steps-fourth.md
python3 trace-stats/cross-fourth.py >cross-fourth.md
python3 trace-stats/regions-fourth.py >regions-fourth.md
PYTHONPATH=. python3 trace-stats/comm-fourth.py >comm-fourth.md
```

The checks cover loaded weights, actual token and label slices, layer shapes,
two stateful AK steps in eager mode and CUDA Graph replay, per-layer FP32 references
for activations, input gradients and weight gradients (relative error ≤ 0.025),
optimizer state and replicated copies. Single-step Nsight captures check the FA3
kernels separately from timing.

Batch A runs AK, TP8 and AsyncTP8. Batch B reverses that order. Each launch warms up
three pairs and measures nine pairs. Both steps in a pair share live optimizer
state. Each new pair starts from the same initialization. The timer covers the
training computation, loss, backward, communication and update. AK stages the
complete GPU input before timing and performs CP placement inside replay. TorchTitan
starts from the CPU microbatch at `TrainingEngine.forward_backward` and ends at
`optim_step`. For each step use the slowest of 16 CUDA Event times. Average the
two steps of each pair, then report the median and sample standard deviation across
nine pairs. Individual rank measurements and global losses are in the matching
`node0/matched-full4-*.log` files. The scripts keep a separate synchronized wall clock.

## Optional historical AutoParallel invocation

The earlier AP attempt used the default overlap path with replicated token inputs
and a matrix memory budget. Its first forward did not finish. It has no timing row
under the final input contract. Run this separately in an idle allocation after
the matched runs. Supply the freshly generated case for the shared launcher.
The historical AP invocation used the earlier full-model case.

```bash
cp train04/case.pkl.gz ap/eight/full/
bash both.sh ap apv1 run-eight.sh full ap verify 29628
```

The launcher has a 2000-second timeout. Inspect `apv1.log` and `apv1.exit` on each
host. The original job was stopped during forward. The graph and placement output
are under `ak-8b-run/eight/full/` on rank 0. To read generated collective call sites
after compilation, run `bash both.sh view cg1 collect-ops.sh` and then `bash fetch.sh`
after both `cg1.exit` files appear.
