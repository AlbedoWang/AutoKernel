"""Communication inside one event graph -- a decode-style fragment on 8 GPUs as
one persistent program per GPU: the O projection (my heads' partial of Y over every row) pushes each row block to its owner
(receive slot + a release-add on the owner's progress word), and the next RMSNorm on my row block sums my partial and the
received ones -- after waiting, inside the program, for the progress words the peers write (wait_remote).  Every
remote-waiting task also waits for all of its own program's pushing tasks (no CTA blocks on a peer before its own pushes
are out: deadlock-free across GPUs).  G1 vs the fp64 reference, G3 with random task delays, both schedulers.
usage: PYTHONHASHSEED=0 torchrun --nproc_per_node=8 -m tests.gpu.test_program_comm [--soak 100]"""
import argparse
import os

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.distributed as dist  # noqa: E402

from autokernel.codegen.program import ProgramKernel  # noqa: E402
from autokernel.runtime.sync import Symm  # noqa: E402
from autokernel.kernel.expr import Const, Tensor, rsqrt, rsum  # noqa: E402
from autokernel.kernel.kir import BoundaryTensor, KernelGraph, cta_tiling, derive, gpu_tiling  # noqa: E402
from autokernel.kernel.lower_plan import lower_plan  # noqa: E402
from autokernel.kernel.refeval import rel_err  # noqa: E402
from autokernel.search.program import Body, build_program  # noqa: E402

EPS = 1e-6


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--soak", type=int, default=100)
    args = ap.parse_args()
    rank, n = int(os.environ["RANK"]), int(os.environ["WORLD_SIZE"])
    torch.cuda.set_device(rank)
    from autokernel.runtime.nccl_env import configure_nccl; configure_nccl()  # noqa: E702 (before NCCL init)
    dist.init_process_group("nccl", device_id=torch.device("cuda", rank))
    M, C, E = 32 * n, 64, 256              # rows (tokens), my heads' width, model width
    blk = M // n
    O, W = Tensor("O", ("m", "c")), Tensor("W", ("c", "e"))
    kg1 = KernelGraph("oproj", {"m": M, "c": C, "e": E}, ["m", "c", "e"], {"O": BoundaryTensor("O", ("m", "c")), "W": BoundaryTensor("W", ("c", "e"))},
                      {"Y": rsum("c", O * W)})
    p1 = lower_plan(derive(kg1, gpu_tiling(kg1.key, grid=(("m", 16), ("e", 64))), cta_tiling(kg1.key, consumer_wgs=1)))
    Y, Gm = Tensor("Y", ("m", "e")), Tensor("G", ("e",))
    kg2 = KernelGraph("norm", {"m": blk, "e": E}, ["m", "e"], {"Y": BoundaryTensor("Y", ("m", "e")), "G": BoundaryTensor("G", ("e",))},
                      {"Xn": Y * rsqrt(rsum("e", Y * Y) * Const(1.0 / E) + Const(EPS)) * Gm})
    p2 = lower_plan(derive(kg2, gpu_tiling(kg2.key, grid=(("m", 4),)), cta_tiling(kg2.key, consumer_wgs=1)))
    bodies = [Body("oproj", p1, ("O", "W"), ("Y",)), Body("norm", p2, ("Y", "G"), ("Xn",))]
    prog, _ = build_program(bodies, [], 64)
    # every norm task waits for every oproj task of this program (pushes out first), and for the peers' progress words
    from autokernel.search.program import producers_of  # noqa: F401
    ev = prog.n_events
    prog.n_events += 1
    prog.need.append(sum(1 for t in prog.tasks if t.body == 0))
    for t in prog.tasks:
        if t.body == 0:
            t.signal.add(ev)
        else:
            t.wait.append((ev, prog.need[ev]))
    from autokernel.search.program import list_schedule
    prog.lists, _ = list_schedule(prog.tasks, prog.need, 64, lambda t: float(t.u1 - t.u0))
    symm = Symm()
    g = torch.Generator().manual_seed(0)
    Of = [torch.randn(M, C, generator=g).to(torch.bfloat16) for _ in range(n)]          # every rank's heads
    Wf = [(torch.randn(C, E, generator=g) / 8).to(torch.bfloat16) for _ in range(n)]
    Gf = (1 + 0.1 * torch.randn(E, generator=g)).to(torch.bfloat16)
    Yref = sum(o.double() @ w.double() for o, w in zip(Of, Wf))
    yb = Yref[rank * blk:(rank + 1) * blk]
    ref = (yb / np.sqrt((yb ** 2).mean(1, keepdim=True) + EPS) * Gf.double()).numpy()
    own = torch.zeros(blk, E, dtype=torch.bfloat16, device="cuda")
    recv, peers = symm.tensor(((n - 1) * blk, E), torch.bfloat16)
    prog_w, peer_prog = symm.flags(n)
    ptab = torch.tensor([recv.data_ptr() if j == rank else peers[j].data_ptr() for j in range(n)], dtype=torch.int64, device="cuda")
    pptab = torch.tensor([prog_w.data_ptr() if j == rank else peer_prog[j].data_ptr() for j in range(n)], dtype=torch.int64, device="cuda")
    # the norm reads my partial and the n-1 received slots: a pointer table of local addresses (peer_sum)
    stab = torch.tensor([own.data_ptr()] + [recv.data_ptr() + 2 * E * blk * s for s in range(n - 1)], dtype=torch.int64, device="cuda")
    out = torch.empty(blk, E, dtype=torch.bfloat16, device="cuda")
    pk = ProgramKernel(prog, bindings=[({}, {}, {"Y": "push"}), ({}, {"Y": "peer_sum"}, {})])
    tiles_per_block = (blk // 16) * (E // 64)                 # oproj tiles writing one row block
    err = symm.err

    def run(it, sched, delay):
        waits = {i: [(prog_w.data_ptr() + 4 * s, tiles_per_block * it) for s in range(n - 1)]
                 for i, t in enumerate(prog.tasks) if t.body == 1}
        pk.set_remote(waits)
        pk.bind([({"O": Of[rank].cuda(), "W": Wf[rank].cuda()}, {"Y": own}, {},
                  {"Y": dict(peer=ptab.data_ptr(), prog=prog_w.data_ptr() + 4 * (n - 1), peer_prog=pptab.data_ptr(), blk=blk, self=rank, n=n)}),
                 ({"Y": own, "G": Gf.cuda()}, {"Xn": out}, {"Y": dict(peer=stab.data_ptr(), n=n, self=0)}, {})], "cuda", err.data_ptr())
        pk(err=err.data_ptr(), sched=sched, delay_ns=delay)
    torch.cuda.synchronize()
    dist.barrier()
    it, worst, rows = 0, 0.0, []
    for sched in ("static", "queue"):
        for r in range(1 + args.soak):
            it += 1
            run(it, sched, 0 if r == 0 else 20000)
            torch.cuda.synchronize()
            dist.barrier()                                # slots are rewritten next round only after every norm read them
            if r == 0 or r == args.soak:
                worst = max(worst, rel_err(out.double().cpu().numpy(), ref))
    e = torch.tensor([worst, float(symm.check_err())], device="cuda")
    dist.all_reduce(e, op=dist.ReduceOp.MAX)
    if rank == 0:
        ok = e[0].item() < 2e-2 and e[1].item() == 0
        print(f"program with push + remote read (8 GPUs): tasks {len(prog.tasks)} events {prog.n_events}  G1 rel {e[0].item():.2e}  "
              f"G3 x{args.soak} per scheduler {'clean' if e[1].item() == 0 else 'ERR'}  {'OK' if ok else 'FAIL'}", flush=True)
    dist.barrier()
    os._exit(0)


if __name__ == "__main__":
    main()
