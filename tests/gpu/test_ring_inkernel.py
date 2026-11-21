"""Ring attention inside one generated kernel, assembled from the parts only --
the flash-attention plan, K / V bound `staged` (Real(ce, tile, owner)), the key loop rotated so that my own block comes
first and the others in arrival order, T-1 CE copies per part each followed by a flag.  G1 against the fp64 reference,
G3 (random delays on the copy stream, many rounds, ERR clean), and its time next to the per-step ring
(runtime/serial_exec.py: one library attention launch per step, CE pulls) on the same shape.
usage: PYTHONHASHSEED=0 torchrun --nproc_per_node=8 -m tests.gpu.test_ring_inkernel [--soak 100]"""
import argparse
import os

import torch  # noqa: E402
import torch.distributed as dist  # noqa: E402

from autokernel.codegen.general import WarpKernel  # noqa: E402
from autokernel.runtime.sync import Symm, write_value  # noqa: E402
from autokernel.kernel.kir import cta_tiling, derive, gpu_tiling  # noqa: E402
from autokernel.kernel.lower_ops import lower  # noqa: E402
from autokernel.kernel.lower_plan import lower_plan  # noqa: E402
from autokernel.kernel.refeval import rel_err  # noqa: E402
from autokernel.kernel.sim import reference  # noqa: E402
from tests.helpers import kernel_graphs as G  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--soak", type=int, default=100)
    ap.add_argument("--rows", type=int, default=128, help="query / key rows per rank")
    ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--d", type=int, default=64)
    ap.add_argument("--chunks", type=int, default=2)
    ap.add_argument("--no_rotate", action="store_true")
    ap.add_argument("--delay_where", default="copy", help="copy | none")
    args = ap.parse_args()
    rank, n = int(os.environ["RANK"]), int(os.environ["WORLD_SIZE"])
    torch.cuda.set_device(rank)
    from autokernel.runtime.nccl_env import configure_nccl; configure_nccl()  # noqa: E702 (before NCCL init)
    dist.init_process_group("nccl", device_id=torch.device("cuda", rank))
    blk, H, D, ch = args.rows, args.heads, args.d, args.chunks
    S = blk * n
    # my query block against every key, causal (global row positions: the mask's runtime row base)
    gl = G.attention_graph(s=blk, k=S, h=H, d=D, causal=True)
    kg = lower(gl, ["attn"], G.no_tiling(gl))
    plan = derive(kg, gpu_tiling(kg.key, grid=(("s", 64), ("h", 1)), serial=(("k", blk // ch),)), cta_tiling(kg.key, consumer_wgs=1))
    P = lower_plan(plan)
    k = WarpKernel(P, src_modes={"K": "staged", "V": "staged"}, rotate=() if args.no_rotate else ("k",))
    gen = torch.Generator().manual_seed(0)
    Qf, Kf, Vf = (torch.randn(S, H, D, generator=gen).to(torch.bfloat16) for _ in range(3))
    gf = G.attention_graph(s=S, k=S, h=H, d=D, causal=True)
    kgf = lower(gf, ["attn"], G.no_tiling(gf))
    ref = reference(kgf, {"Q": Qf.double().numpy(), "K": Kf.double().numpy(), "V": Vf.double().numpy()})
    symm = Symm()
    bufs, flags = {}, {}
    for t, full in (("K", Kf), ("V", Vf)):
        b, peers = symm.tensor((S, H, D), torch.bfloat16)
        b.copy_(full.cuda())                      # my block is mine; the others are overwritten by the copies
        bufs[t] = (b, peers)
    fl, _ = symm.flags(2 * (n - 1) * ch)
    epoch = torch.zeros(1, dtype=torch.int32, device="cuda")
    Q = Qf[rank * blk:(rank + 1) * blk].contiguous().cuda()
    outs = {"O": torch.empty(blk, H, D, dtype=torch.bfloat16, device="cuda"), "L": torch.empty(blk, H, dtype=torch.float32, device="cuda")}
    src = {t: dict(flags=fl.data_ptr() + 4 * i * (n - 1) * ch, epoch=epoch.data_ptr(), blk=blk, chunks=ch, self=rank, n=n)
           for i, t in enumerate(("K", "V"))}
    base = []
    for _ in range(k.em.nmask):
        base += [rank * blk, 0]
    copy = torch.cuda.Stream()
    from autokernel.verify.soak import _delay_lib
    L = _delay_lib()
    ctr = torch.zeros(1, dtype=torch.int32, device="cuda")
    # load the delay kernel's module now: a lazily loaded module waits for the running (spinning) kernel
    L.ak_soak_delay(ctr.data_ptr(), 0, 1, torch.cuda.current_stream().cuda_stream)
    torch.cuda.synchronize()
    rp = blk // ch

    def round_(ep, delays):
        main = torch.cuda.current_stream()
        write_value(epoch, 0, ep)
        copy.wait_stream(main)
        k({"Q": Q, "K": bufs["K"][0], "V": bufs["V"][0]}, outs, stream=main.cuda_stream, src=src, err=symm.err.data_ptr(),
          base=base, rot=0 if args.no_rotate else rank * blk)
        with torch.cuda.stream(copy):
            for kk in range(1, n):                # arrival order: my successor's block first
                j = (rank + kk) % n
                for pt in range(ch):
                    lo = j * blk + pt * rp
                    for i, t in enumerate(("K", "V")):
                        if delays and args.delay_where == "copy":
                            L.ak_soak_delay(ctr.data_ptr(), 20, 1 + 7919 * rank, copy.cuda_stream)
                        b, peers = bufs[t]
                        b[lo:lo + rp].copy_(peers[j][lo:lo + rp])
                        write_value(fl, i * (n - 1) * ch + (kk - 1) * ch + pt, ep)
        main.wait_stream(copy)

    torch.cuda.synchronize()
    dist.barrier()
    round_(1, False)
    torch.cuda.synchronize()
    sl = slice(rank * blk, (rank + 1) * blk)
    e1 = max(rel_err(outs["O"].double().cpu().numpy(), ref["O"][sl]), rel_err(outs["L"].double().cpu().numpy(), ref["L"][sl]))
    first_bad = -1
    if symm.err.item() != 0:
        first_bad = 0
    for r in range(args.soak):
        round_(2 + r, True)
        torch.cuda.synchronize()
        if first_bad < 0 and symm.err.item() != 0:
            first_bad = r + 1
            print(f"[rank {rank}] ERR first set in soak round {r + 1}: word {symm.err.item():#x}; epoch {epoch.item()} "
                  f"flags {fl.tolist()} fl@{fl.data_ptr():#x} ep@{epoch.data_ptr():#x}", flush=True)
        if r % 25 == 24:
            dist.barrier()
    torch.cuda.synchronize()
    e2 = max(rel_err(outs["O"].double().cpu().numpy(), ref["O"][sl]), rel_err(outs["L"].double().cpu().numpy(), ref["L"][sl]))
    err = symm.check_err()
    # timing: the in-kernel ring (no delays), median of 20 rounds; then the per-step ring (SerialExec) on the same shape
    ev = []
    for r in range(25):
        dist.barrier()
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record()
        round_(10000 + r, False)
        b.record()
        b.synchronize()
        ev.append(a.elapsed_time(b))
    t_in = sorted(ev[5:])[len(ev[5:]) // 2]
    t_step = per_step_ring(rank, n, Qf, Kf, Vf, blk, H, D, symm)
    w = torch.tensor([max(e1, e2), float(err), t_in, t_step], device="cuda")
    dist.all_reduce(w, op=dist.ReduceOp.MAX)
    if rank == 0:
        ok = w[0].item() < 2e-2 and w[1].item() == 0
        print(f"in-kernel ring attention: S={S} H={H} D={D} rows/rank {blk} chunks {ch}: G1 rel {w[0].item():.2e}  "
              f"G3 x{args.soak} {'clean' if w[1].item() == 0 else 'ERR'}  {'OK' if ok else 'FAIL'}", flush=True)
        print(f"time (slowest rank, ms): in-kernel {w[2].item():.3f}   per-step launches {w[3].item():.3f}", flush=True)
    dist.barrier()
    os._exit(0)


def per_step_ring(rank, n, Qf, Kf, Vf, blk, H, D, symm):
    """the per-step ring (SerialExec: library attention per step, CE pulls) on the same shape: median ms of 20 runs"""
    from autokernel.runtime.serial_exec import SerialExec
    from autokernel.mesh.ir import BLOCK, Mesh, Tiling, sharded
    from autokernel.mesh.steps import StepReal
    from autokernel.mesh.ir import Graph  # noqa: F401
    from autokernel.workloads.single_op import build
    g, inl, _ = build("C5", dict(S=blk * n, H=H, D=D), mesh=(("u", n),))
    del inl
    tl = Tiling("mesh", "attn", (("u", "s", BLOCK),), (("k", 1, ("u",), BLOCK),))
    from autokernel.mesh.steps import derive_steps
    sp = derive_steps(g, g.op_by_name("attn"), tl)
    ins, peers = {}, {}
    from autokernel.runtime.xfer import RegionCopy
    from autokernel.mesh.regions import full, owned
    for t, x in (("Q", Qf), ("K", Kf), ("V", Vf)):
        reg = owned(g, sp.ins_first[t], rank)
        tile = RegionCopy(full(g, t), reg).take(x).contiguous()
        own, pr = symm.tensor(tuple(tile.shape), torch.bfloat16)
        own.copy_(tile.cuda())
        ins[t], peers[t] = own, pr
    from autokernel.mesh.steps import out_layout
    real = StepReal("owner", "collective")
    outs = {o: torch.empty(RegionCopy(full(g, o), owned(g, out_layout(g, tl, o, real), rank)).shape,
                           dtype=torch.float32 if o == "L" else torch.bfloat16, device="cuda") for o in ("O", "L")}
    ex = SerialExec(g, "attn", tl, real, rank, {}, torch.device("cuda", rank), {t: x.dtype for t, x in ins.items()},
                    {o: x.dtype for o, x in outs.items()}, mover="ce", peers=peers, barrier=symm.barrier)
    for _ in range(3):
        ex.run(ins, outs)
    torch.cuda.synchronize()
    ev = []
    for _ in range(20):
        dist.barrier()
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record()
        ex.run(ins, outs)
        b.record()
        b.synchronize()
        ev.append(a.elapsed_time(b))
    return sorted(ev)[len(ev) // 2]


if __name__ == "__main__":
    main()
