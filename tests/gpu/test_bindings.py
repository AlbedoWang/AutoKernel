"""Every adapter binding of the general engine on every kernel class
it executes, G1 (vs the fp64 reference) and G3 (repeated with random delays on the copy stream and before the kernel,
ERR word clean, results unchanged), 8 GPUs:

  binding                       Src / Dst            companion work                               classes
  (ce, tile)                    staged               CE copy per (block, part) + flag write       gemm, attention, decode, elementwise
  (pull, tensor)                peer                 barrier (inputs ready)                       gemm, attention, decode, elementwise
  (push, tile, owner_acc)       push + owner sum     owner waits on progress words, sums slots    gemm, attention (bwd dK/dV), elementwise
  (., step)                     local                -                                             all
  accumulate                    acc                  -                                             gemm, elementwise
(decode's output is an lse partial, not a plain sum: no push; grouped GEMMs are not general-engine kernels.)
usage: PYTHONHASHSEED=0 torchrun --nproc_per_node=8 -m tests.gpu.test_bindings [--soak 50]"""
import argparse
import os

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.distributed as dist  # noqa: E402

from autokernel.codegen.general import WarpKernel  # noqa: E402
from autokernel.runtime.sync import Symm, wait_value, write_value  # noqa: E402
from autokernel.kernel.expr import Tensor, Unary, rsum  # noqa: E402
from autokernel.kernel.kir import BoundaryTensor, KernelGraph, cta_tiling, derive, gpu_tiling  # noqa: E402
from autokernel.kernel.lower_ops import lower  # noqa: E402
from autokernel.kernel.lower_plan import lower_plan  # noqa: E402
from autokernel.kernel.refeval import rel_err  # noqa: E402
from autokernel.kernel.sim import reference  # noqa: E402
from tests.helpers import kernel_graphs as G  # noqa: E402

TOL = 2e-2


def plan_of(kg, grid, serial=(), relaxed=False):
    return derive(kg, gpu_tiling(kg.key, grid=grid, serial=serial), cta_tiling(kg.key, consumer_wgs=1), relaxed=relaxed)


def kgraph(name, sizes, order, ins, roots, dtypes=None):
    return KernelGraph(name, dict(sizes), list(order), {n: BoundaryTensor(n, a, (dtypes or {}).get(n, "bf16")) for n, a in ins.items()},
                       roots, {}, dict(dtypes or {}))


class Ctx:
    def __init__(self, rank, world, soak):
        self.rank, self.n, self.soak = rank, world, soak
        self.symm = Symm()
        self.copy = torch.cuda.Stream()
        from autokernel.verify.soak import _delay_lib
        self.L = _delay_lib()
        self.ctr = torch.zeros(1, dtype=torch.int32, device="cuda")
        self.epoch = torch.zeros(1, dtype=torch.int32, device="cuda")
        self.it = 0

    def delay(self, stream, max_us=20):
        rc = self.L.ak_soak_delay(self.ctr.data_ptr(), max_us, 1 + 7919 * self.rank, stream.cuda_stream)
        assert rc == 0

    def table(self, own, peers):
        return torch.tensor([own.data_ptr() if j == self.rank else peers[j].data_ptr() for j in range(self.n)],
                            dtype=torch.int64, device="cuda")

    def check_err(self):
        return self.symm.check_err()


def rand(shape, seed, dtype=torch.bfloat16):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(shape, generator=g).to(dtype)


def gathered_input(C: Ctx, name, full_cpu, mode, chunks=2):
    """the canonical full tensor on every rank for `staged` (symmetric, my block local, the rest by CE copies with
    flags) or my block in a symmetric buffer plus the peer table for `peer`; returns (tensor bound, src record, copy fn)"""
    n, r = C.n, C.rank
    blk = full_cpu.shape[0] // n
    if mode == "local":
        return full_cpu.cuda(), {}, None
    if mode == "peer":
        own, peers = C.symm.tensor((blk,) + tuple(full_cpu.shape[1:]), full_cpu.dtype)
        own.copy_(full_cpu[r * blk:(r + 1) * blk].cuda())
        tab = C.table(own, peers)
        C._keep = getattr(C, "_keep", []) + [own, tab]
        return own, dict(peer=tab.data_ptr(), blk=blk, self=r, n=n), None
    buf, peers = C.symm.tensor(tuple(full_cpu.shape), full_cpu.dtype)
    buf.copy_(full_cpu.cuda())                     # every block right on its owner; others are overwritten by copies
    flags, peer_flags = C.symm.flags((n - 1) * chunks)
    C._keep = getattr(C, "_keep", []) + [buf, flags]
    rows_part = blk // chunks

    def copies(epoch):
        """CE pulls of every other block, own block's successor first (arrival order), each part flagged"""
        for k in range(1, n):
            j = (r + k) % n
            for pt in range(chunks):
                lo = j * blk + pt * rows_part
                if C.soak:
                    C.delay(C.copy, 10)
                buf[lo:lo + rows_part].copy_(peers[j][lo:lo + rows_part])
                write_value(flags, (k - 1) * chunks + pt, epoch)
    return buf, dict(flags=flags.data_ptr(), epoch=C.epoch.data_ptr(), blk=blk, chunks=chunks, self=r, n=n), copies


def run_gather_case(C: Ctx, name, kg, plan, full_inputs, shard_names, mode, base=None, rotate=()):
    """inputs `shard_names` block-sharded (bound with `mode`), the rest replicated; outputs = the full reference"""
    P = lower_plan(plan)
    modes = {t: ("staged" if mode == "staged" else "peer" if mode == "peer" else "local") for t in shard_names}
    k = WarpKernel(P, src_modes=modes, rotate=rotate)
    ins, src, copies = {}, {}, []
    for t, x in full_inputs.items():
        if t in shard_names:
            ins[t], src[t], cp = gathered_input(C, t, x, mode)
            if cp is not None:
                copies.append(cp)
        else:
            ins[t] = x.cuda()
    env = {t: x.double().numpy() for t, x in full_inputs.items()}
    ref = reference(kg, env)
    outs = {o: torch.empty(ref[o].shape, dtype=torch.float32 if kg.dtypes.get(o) == "fp32" else torch.bfloat16, device="cuda")
            for o in k.outputs}
    torch.cuda.synchronize()
    dist.barrier()
    worst = 0.0
    iters = 1 + (C.soak if C.soak else 0)
    main = torch.cuda.current_stream()
    for it in range(iters):
        C.it += 1
        ep = C.it
        write_value(C.epoch, 0, ep)                 # this round's epoch, before the kernel reads it
        C.copy.wait_stream(main)
        if C.soak:
            C.delay(main)
        k(ins, outs, stream=main.cuda_stream, src=src, err=C.symm.err.data_ptr(), base=base,
          rot=(C.rank * (list(full_inputs.values())[0].shape[0] // C.n) if rotate else 0))
        with torch.cuda.stream(C.copy):
            for cp in copies:
                cp(ep)
        main.wait_stream(C.copy)
        torch.cuda.synchronize()
        dist.barrier()                              # nobody re-copies into a buffer a peer still reads
        if it == 0 or it == iters - 1:
            for o in k.outputs:
                worst = max(worst, rel_err(outs[o].double().cpu().numpy(), ref[o]))
    err = C.check_err()
    return worst, err


def run_push_case(C: Ctx, name, kg_local, plan, local_inputs, out_name, full_ref_rows):
    """every rank computes a partial of output `out_name` over all rows; rows are pushed to their block owners; the owner
    waits on its progress words and sums own + received slots.  full_ref_rows: the reference of the summed output"""
    n, r = C.n, C.rank
    P = lower_plan(plan)
    k = WarpKernel(P, dst_modes={out_name: "push"})
    rows = full_ref_rows.shape[0]
    blk = rows // n
    rest = tuple(full_ref_rows.shape[1:])
    own = torch.zeros((blk,) + rest, dtype=torch.bfloat16, device="cuda")
    recv, peers = C.symm.tensor(((n - 1) * blk,) + rest, torch.bfloat16)
    prog, peer_prog = C.symm.flags(n)              # slots 0..n-2: senders; slot n-1: my own tiles
    ptab = C.table(recv, peers)
    pptab = torch.tensor([prog.data_ptr() if j == r else peer_prog[j].data_ptr() for j in range(n)], dtype=torch.int64, device="cuda")
    C._keep = getattr(C, "_keep", []) + [own, recv, prog, ptab, pptab]
    outs = {o: (own if o == out_name else torch.zeros(1, device="cuda")) for o in k.outputs}
    others = [o for o in k.outputs if o != out_name]
    for o in others:                                # other outputs (e.g. dQ) are local: full-size scratch
        outs[o] = torch.empty([kg_local.axes[a] for a in _root_axes(kg_local, o)], dtype=torch.bfloat16, device="cuda")
    dst = {out_name: dict(peer=ptab.data_ptr(), prog=prog.data_ptr() + 4 * (n - 1), peer_prog=pptab.data_ptr(), blk=blk, self=r, n=n)}
    ins = {t: x.cuda() for t, x in local_inputs.items()}
    # tiles writing one row block from one sender: grid tiles over the row axis per block x tiles over the other grid axes
    row = _root_axes(kg_local, out_name)[0]
    gt = dict(P.grid)
    per = (blk // gt.get(row, blk)) * int(np.prod([kg_local.axes[a] // t for a, t in P.grid if a != row and a in _root_axes(kg_local, out_name)] or [1]))
    torch.cuda.synchronize()
    dist.barrier()
    worst = 0.0
    iters = 1 + (C.soak if C.soak else 0)
    main = torch.cuda.current_stream()
    for it in range(iters):
        if C.soak:
            C.delay(main)
        k(ins, outs, stream=main.cuda_stream, dst=dst, err=C.symm.err.data_ptr())
        for s_ in range(n):                         # every sender's tiles (and mine) landed
            wait_value(prog, s_, per * (it + 1))
        total = own.float() + recv.float().view(n - 1, blk, *rest).sum(0)
        torch.cuda.synchronize()
        dist.barrier()                              # the slots are rewritten next round only after everyone summed
        if it == 0 or it == iters - 1:
            worst = max(worst, rel_err(total.double().cpu().numpy(), full_ref_rows[r * blk:(r + 1) * blk]))
    return worst, C.check_err()


def run_lamport_case(C: Ctx, name, kg, plan, parts, lam):
    """input `lam` is a partial on every rank (parts[r]); the kernel sums the partials through its own Lamport exchange"""
    n, r = C.n, C.rank
    P = lower_plan(plan)
    k = WarpKernel(P, src_modes={lam: "lamport"})
    x = parts[r][lam].cuda()
    N = x.numel()
    lb, peers = C.symm.tensor((3 * n * N,), torch.bfloat16)
    lb.view(torch.int16).fill_(-32768)
    plb = C.table(lb, peers)
    meta = torch.zeros(4 + k.em.grid_units, dtype=torch.int32, device="cuda")
    C._keep = getattr(C, "_keep", []) + [lb, plb, meta]
    ins = {t: (x if t == lam else v.cuda()) for t, v in parts[r].items()}
    env = {t: (sum(pp[t].double() for pp in parts) if t == lam else v.double()).numpy() for t, v in parts[r].items()}
    ref = reference(kg, env)
    outs = {o: torch.empty(ref[o].shape, dtype=torch.bfloat16, device="cuda") for o in k.outputs}
    src = {lam: dict(flags=lb.data_ptr(), peer=plb.data_ptr(), epoch=meta.data_ptr(), blk=N, self=r, n=n)}
    torch.cuda.synchronize()
    dist.barrier()                                  # every buffer armed before anyone pushes
    worst = 0.0
    iters = 4 + (C.soak if C.soak else 0)           # slots rotate every launch
    main = torch.cuda.current_stream()
    for it in range(iters):
        if C.soak:
            C.delay(main)
        k(ins, outs, stream=main.cuda_stream, src=src, err=C.symm.err.data_ptr())
        if it < 4 or it == iters - 1:
            torch.cuda.synchronize()
            for o in k.outputs:
                worst = max(worst, rel_err(outs[o].double().cpu().numpy(), ref[o]))
    torch.cuda.synchronize()
    dist.barrier()
    return worst, C.check_err()


def _root_axes(kg, o):
    from autokernel.kernel.expr import axes_of
    root = kg.outputs.get(o, kg.stats.get(o))
    return tuple(a for a in kg.order if a in axes_of(root))


# ----------------------------------------------------------------------------------------------- cases
def gemm_case(n):
    M, K, N = 32 * n, 128, 64
    X, W = Tensor("X", ("m", "k")), Tensor("W", ("k", "n"))
    kg = kgraph("gemm", {"m": M, "k": K, "n": N}, ["m", "k", "n"], {"X": ("m", "k"), "W": ("k", "n")}, {"Y": rsum("k", X * W)})
    return kg, plan_of(kg, (("m", 32), ("n", 64)), (("k", 64),)), {"X": rand((M, K), 1), "W": rand((K, N), 2)}, ["X"]


def attention_case(n):
    kg = lower(G.attention_graph(s=64, k=32 * n, h=2, d=64), ["attn"], G.no_tiling(G.attention_graph(s=64, k=32 * n, h=2, d=64)))
    plan = plan_of(kg, (("s", 64), ("h", 1)), (("k", 32),))
    ins = {"Q": rand((64, 2, 64), 3), "K": rand((32 * n, 2, 64), 4), "V": rand((32 * n, 2, 64), 5)}
    return kg, plan, ins, ["K", "V"]


def decode_case(n):
    g = G.attention_graph(s=8, k=128 * n, h=4, d=64)
    kg = lower(g, ["attn"], G.no_tiling(g))
    plan = plan_of(kg, (("h", 1), ("k", 128 * n // 4)), (("k", 64),))
    ins = {"Q": rand((8, 4, 64), 6), "K": rand((128 * n, 4, 64), 7), "V": rand((128 * n, 4, 64), 8)}
    return kg, plan, ins, ["K", "V"]


def ew_case(n):
    M, E = 32 * n, 256
    X = Tensor("X", ("m", "e"))
    kg = kgraph("ew", {"m": M, "e": E}, ["m", "e"], {"X": ("m", "e")}, {"Y": X * Unary("sigmoid", X)})
    return kg, plan_of(kg, (("m", 16), ("e", 128))), {"X": rand((M, E), 9)}, ["X"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--soak", type=int, default=50)
    args = ap.parse_args()
    rank, world = int(os.environ["RANK"]), int(os.environ["WORLD_SIZE"])
    torch.cuda.set_device(rank)
    from autokernel.runtime.nccl_env import configure_nccl; configure_nccl()  # noqa: E702 (before NCCL init)
    dist.init_process_group("nccl", device_id=torch.device("cuda", rank))
    rows = []

    def record(name, mode, worst, err):
        w = torch.tensor([worst, float(err)], device="cuda")
        dist.all_reduce(w, op=dist.ReduceOp.MAX)
        ok = w[0].item() <= TOL and w[1].item() == 0
        rows.append(ok)
        if rank == 0:
            print(f"{name:10s} {mode:8s} G1 rel {w[0].item():.2e}  G3 {'clean' if w[1].item() == 0 else 'ERR'}  {'OK' if ok else 'FAIL'}", flush=True)

    for soak_pass in (0, args.soak):
        C = Ctx(rank, world, soak_pass)
        tag = "G1" if not soak_pass else f"G3x{soak_pass}"
        if rank == 0:
            print(f"== {tag}", flush=True)
        for name, fn in (("gemm", gemm_case), ("attention", attention_case), ("decode", decode_case), ("ew", ew_case)):
            kg, plan, ins, sh = fn(world)
            for mode in ("local", "staged", "peer"):
                worst, err = run_gather_case(C, name, kg, plan, ins, sh, mode)
                record(name, mode, worst, err)
        # push: partial sums over a split input, rows pushed to their owners
        # gemm: Y = sum_r X[:, k_r] W[k_r, :]
        M, K, N = 32 * world, 16 * world, 64
        Xf, Wf = rand((M, K), 11), rand((K, N), 12)
        kl = 16
        X, W = Tensor("X", ("m", "k")), Tensor("W", ("k", "n"))
        kg = kgraph("gemm_p", {"m": M, "k": kl, "n": N}, ["m", "k", "n"], {"X": ("m", "k"), "W": ("k", "n")}, {"Y": rsum("k", X * W)})
        ref = (Xf.double() @ Wf.double()).numpy()
        worst, err = run_push_case(C, "gemm", kg, plan_of(kg, (("m", 32), ("n", 64))),
                                   {"X": Xf[:, rank * kl:(rank + 1) * kl].contiguous(), "W": Wf[rank * kl:(rank + 1) * kl].contiguous()}, "Y", ref)
        record("gemm", "push", worst, err)
        # elementwise: Y = 2 * X_r with X = sum_r X_r
        Ms, E = 32 * world, 128
        parts = [rand((Ms, E), 20 + j) for j in range(world)]
        Xr = Tensor("X", ("m", "e"))
        from autokernel.kernel.expr import Const
        kg = kgraph("ew_p", {"m": Ms, "e": E}, ["m", "e"], {"X": ("m", "e")}, {"Y": Xr * Const(2.0)})
        ref = (2.0 * sum(p.double() for p in parts)).numpy()
        worst, err = run_push_case(C, "ew", kg, plan_of(kg, (("m", 16), ("e", 128))), {"X": parts[rank]}, "Y", ref)
        record("ew", "push", worst, err)
        # attention backward: my query rows' dK / dV partials for every key, key blocks pushed to their owners
        worst, err = attn_bwd_push(C, world)
        record("attention", "push", worst, err)
        # Lamport: a partial input summed by the kernel's own exchange (elementwise and GEMM)
        Ml, El = 64, 256
        Xl = Tensor("X", ("m", "e"))
        kg = kgraph("ew_l", {"m": Ml, "e": El}, ["m", "e"], {"X": ("m", "e")}, {"Y": Xl * Unary("sigmoid", Xl)})
        parts = [{"X": rand((Ml, El), 50 + j) * 0.3} for j in range(world)]
        worst, err = run_lamport_case(C, "ew", kg, plan_of(kg, (("m", 16), ("e", 128))), parts, "X")
        record("ew", "lamport", worst, err)
        Xg, Wg = Tensor("X", ("m", "k")), Tensor("W", ("k", "n"))
        kg = kgraph("gemm_l", {"m": 64, "k": 128, "n": 64}, ["m", "k", "n"], {"X": ("m", "k"), "W": ("k", "n")}, {"Y": rsum("k", Xg * Wg)})
        Wl = rand((128, 64), 60)
        parts = [{"X": rand((64, 128), 70 + j) * 0.3, "W": Wl} for j in range(world)]
        worst, err = run_lamport_case(C, "gemm", kg, plan_of(kg, (("m", 32), ("n", 64)), (("k", 64),)), parts, "X")
        record("gemm", "lamport", worst, err)
        # accumulate into an existing output (single GPU semantics, every rank)
        kg, plan, ins, _ = gemm_case(world)
        k = WarpKernel(lower_plan(plan), dst_modes={"Y": "acc"})
        Z = rand((32 * world, 64), 30)
        out = Z.cuda().clone()
        k({t: x.cuda() for t, x in ins.items()}, {"Y": out})
        torch.cuda.synchronize()
        ref = Z.double().numpy() + (ins["X"].double() @ ins["W"].double()).numpy()
        record("gemm", "acc", rel_err(out.double().cpu().numpy(), ref), 0)
    if rank == 0:
        print("ALL OK" if all(rows) else f"{rows.count(False)} FAILED", flush=True)
    dist.barrier()
    os._exit(0 if all(rows) else 1)


def attn_bwd_push(C: Ctx, n):
    """rank r: query rows block r (causal, global positions via the mask's row base); every key; dK / dV partials
    over my queries pushed by key block to their owners; owner sums = the full backward's dK / dV of its keys"""
    from autokernel.mesh.autodiff import backward
    S, H, D = 16 * n, 2, 32
    g = G.attention_graph(s=S, k=S, h=H, d=D, causal=True)
    backward(g)
    bwd = next(o for o in g.ops if o.kind == "attention_bwd")
    fwd = next(o for o in g.ops if o.kind == "attention")
    kg_full = lower(g, [bwd.name], G.no_tiling(g))
    kf = lower(g, [fwd.name], G.no_tiling(g))
    Q, K, V, dO = rand((S, H, D), 41), rand((S, H, D), 42), rand((S, H, D), 43), rand((S, H, D), 44)
    envf = {"Q": Q.double().numpy(), "K": K.double().numpy(), "V": V.double().numpy()}
    fr = reference(kf, envf)
    O = torch.from_numpy(fr["O"]).to(torch.bfloat16)
    L = torch.from_numpy(fr["L"]).float()
    q_t, k_t, v_t, o_t, do_t, l_t = bwd.inputs
    env = {q_t: Q, k_t: K, v_t: V, o_t: O, do_t: dO, l_t: L}
    ref = reference(kg_full, {t: x.double().numpy() for t, x in env.items()})
    dk_t = bwd.outputs[1]
    # my local graph: S/n query rows, every key; causal positions: rows offset by r * S / n (runtime mask base)
    blk = S // n
    gl = G.attention_graph(s=blk, k=S, h=H, d=D, causal=True)
    backward(gl)
    bl = next(o for o in gl.ops if o.kind == "attention_bwd")
    kg = lower(gl, [bl.name], G.no_tiling(gl))
    plan = plan_of(kg, (("h", 1),), (("s", blk // 2),), relaxed=True)
    r = C.rank
    sl = slice(r * blk, (r + 1) * blk)
    ins = {q_t: Q[sl], k_t: K, v_t: V, o_t: O[sl], do_t: dO[sl], l_t: L[sl]}
    P = lower_plan(plan)
    k = WarpKernel(P, storage={dk_t: kg.inputs[k_t].axes}, dst_modes={dk_t: "push"})       # keys leading: rows = keys
    own = torch.zeros((blk, H, D), dtype=torch.bfloat16, device="cuda")
    recv, peers = C.symm.tensor(((n - 1) * blk, H, D), torch.bfloat16)
    prog, peer_prog = C.symm.flags(n)
    ptab = C.table(recv, peers)
    pptab = torch.tensor([prog.data_ptr() if j == r else peer_prog[j].data_ptr() for j in range(n)], dtype=torch.int64, device="cuda")
    C._keep = getattr(C, "_keep", []) + [own, recv, prog, ptab, pptab]
    outs = {o: (own if o == dk_t else torch.empty([kg.axes[a] for a in _root_axes(kg, o)], dtype=torch.bfloat16, device="cuda"))
            for o in k.outputs}
    dst = {dk_t: dict(peer=ptab.data_ptr(), prog=prog.data_ptr() + 4 * (n - 1), peer_prog=pptab.data_ptr(), blk=blk, self=r, n=n)}
    nmask = k.em.nmask
    base = []
    for _ in range(nmask):
        base += [r * blk, 0]
    per = H                                             # one tile per head writes every key row: one add per block
    torch.cuda.synchronize()
    dist.barrier()
    worst = 0.0
    iters = 1 + (C.soak if C.soak else 0)
    main = torch.cuda.current_stream()
    for it in range(iters):
        if C.soak:
            C.delay(main)
        k({t: x.cuda() for t, x in ins.items()}, outs, stream=main.cuda_stream, dst=dst, err=C.symm.err.data_ptr(), base=base)
        for s_ in range(n):
            wait_value(prog, s_, per * (it + 1))
        total = own.float() + recv.float().view(n - 1, blk, H, D).sum(0)
        torch.cuda.synchronize()
        dist.barrier()
        if it == 0 or it == iters - 1:
            dk_axes = _root_axes(kg_full, dk_t)
            refk = np.transpose(ref[dk_t], [dk_axes.index(a) for a in kg.inputs[k_t].axes])
            worst = max(worst, rel_err(total.double().cpu().numpy(), refk[r * blk:(r + 1) * blk]))
    return worst, C.check_err()


if __name__ == "__main__":
    main()
