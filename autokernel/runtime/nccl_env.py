"""NCCL settings the executor needs; applied before the first communicator is created (NCCL reads them once).

NCCL_GRAPH_REGISTER=0: inside a CUDA-graph capture NCCL registers the user buffers of a collective for zero-copy.
Buffers in torch symmetric memory (cuMem / VMM, runtime/symm.py) are passed to NCCL whenever a NCCL mover or collective
reads a view of a symmetric holder (e.g. a serial op's visiting input aliased into a fused stream's staging buffer);
with registration on, the captured exchange never completes (W1 L4 step, serial dW op, hung in replay on every
rank while eager steps were correct; the same op alone replays with registration off).

NCCL_GRAPH_MIXING_SUPPORT=0: with mixing support NCCL orders its captured collectives through one external event
(EVENT_RECORD / EVENT_WAIT graph nodes on the same event from both the compute- and the comm-stream branches), so a
collective can wait for an unrelated record on the other branch: Llama-3 8B training plan l8b_train_lib_fix2, every
rank idled ~310 us before each optimizer-phase reduce-scatter, replay 211.5 ms; 176.5 ms with it off.  The executor
never has a graph replay and eager NCCL calls in flight together (replays are synchronized before any eager call)."""
import os

REQUIRED = {"NCCL_GRAPH_REGISTER": "0", "NCCL_GRAPH_MIXING_SUPPORT": "0"}


def configure_nccl():
    """call before torch.distributed.init_process_group"""
    for k, v in REQUIRED.items():
        os.environ[k] = v


def check_nccl():
    bad = {k: os.environ.get(k) for k, v in REQUIRED.items() if os.environ.get(k) != v}
    if bad:
        raise RuntimeError(f"NCCL settings {bad} differ from {REQUIRED}: call autokernel.runtime.nccl_env.configure_nccl() before "
                           "init_process_group (graph replay of collectives on symmetric memory hangs otherwise)")
