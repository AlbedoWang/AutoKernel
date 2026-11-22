"""Mesh-level serial ops (ring / streamed) executed by runtime/serial_exec.SerialExec on 8 GPUs, every
legal serial tiling of every op kind (sampled), every route and merge site, meshes 8 / 2x4 / 4x2; each rank's
destination tile vs the global fp32 reference (a partial left to a collective: the sum over the serial group).
usage: PYTHONHASHSEED=0 torchrun --nproc_per_node=8 -m tests.gpu.test_serial_nd [--per_op N] [--bf16]"""
import argparse
import os
import random

import torch  # noqa: E402
import torch.distributed as dist  # noqa: E402

from autokernel.runtime import lib  # noqa: E402
from autokernel.runtime.harness import seeded_values  # noqa: E402
from autokernel.runtime.serial_exec import SerialExec  # noqa: E402
from autokernel.runtime.xfer import RegionCopy, groups  # noqa: E402
from autokernel.mesh import candidates as C  # noqa: E402
from autokernel.mesh.ir import Illegal  # noqa: E402
from autokernel.mesh.regions import full, owned  # noqa: E402
from autokernel.mesh.steps import StepReal, derive_steps, out_layout  # noqa: E402

KINDS = ("einsum", "rowwise", "attention", "attention_bwd", "elementwise")


def graphs(mesh, bf16):
    from autokernel.mesh.autodiff import backward
    from autokernel.workloads.llama import build as llama
    from autokernel.workloads.transformer_layer import build as w1
    if bf16:                                       # cuDNN pieces: head dim 64, longer sequences
        g = w1(L=1, M=512, e=256, h=4, d=64, f=512, mesh=mesh)
        backward(g)
        return [("w1", g)]
    g = w1(L=1, M=64, e=32, h=8, d=4, f=64, mesh=mesh)
    backward(g)
    lg = llama(L=1, B=8, S=16, e=16, h=8, d=4, f=32, mesh=mesh)
    backward(lg)
    qg = llama(L=1, B=8, S=16, e=16, h=8, d=4, f=32, mesh=mesh, kv=2)          # GQA: 2 KV heads, groups of 4
    backward(qg)
    return [("w1", g), ("llama", lg), ("gqa", qg)]


def reals(sp):
    out = []
    for route in (("owner", "neighbor") if sp.arrive and sp.T > sp.chunks else ("owner",)):
        sites = ("collective", "owner_acc", "carry") if any(r == "partial" for r in sp.out_rule.values()) else ("collective",)
        for site in sites:
            out.append(StepReal(route, site))
    return out



def _lse_fold(g, op, o, l, oc, lc):
    """the test's reference merge: (o, l) <- log-sum-exp merge with (oc, lc), in the operand layout (o normalized)"""
    from autokernel.runtime import lib
    L = torch.logaddexp(l, lc)
    Ls = torch.where(torch.isinf(L), torch.zeros_like(L), L)
    oo, lo = op.outputs
    la, oa = lib._op_axes(g, op, lo), lib._op_axes(g, op, oo)
    keep = [a for a in oa if a in la]

    def bcast(w):
        wl = lib._split(g, lo, w).permute([la.index(a) for a in keep])
        sizes = dict(zip(keep, wl.shape))
        return wl.reshape([sizes.get(a, 1) for a in oa])
    wa, wb = bcast(torch.exp(l - Ls)), bcast(torch.exp(lc - Ls))
    lib._split(g, oo, o).mul_(wa).add_(lib._split(g, oo, oc) * wb)
    l.copy_(L)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--per_op", type=int, default=12, help="serial tilings sampled per op")
    ap.add_argument("--bf16", action="store_true")
    ap.add_argument("--tol", type=float, default=None)
    args = ap.parse_args()
    rank, world = int(os.environ["RANK"]), int(os.environ["WORLD_SIZE"])
    torch.cuda.set_device(rank)
    from autokernel.runtime.nccl_env import configure_nccl; configure_nccl()  # noqa: E702 (before NCCL init)
    dist.init_process_group("nccl", device_id=torch.device("cuda", rank))
    dt = torch.bfloat16 if args.bf16 else torch.float32
    tol = args.tol or (3e-2 if args.bf16 else 1e-4)
    n_ok = n_bad = n_unsup = 0
    for shape in ((8,), (2, 4), (4, 2)):
        mesh = (("u", 8),) if len(shape) == 1 else (("a", shape[0]), ("b", shape[1]))
        for gname, g in graphs(mesh, args.bf16):
            pgs = groups(g.mesh, rank) if len(shape) > 1 else {}
            vals = seeded_values(g, seed=0)
            ref = lib.reference(g, vals, dtype=torch.float32)
            for op in g.ops:
                if op.kind not in KINDS or op.phase == "opt":
                    continue
                try:
                    tls = [t for t in C.tilings(g, op, serial=True) if t.mesh_serial]
                except (Illegal, KeyError, NotImplementedError):
                    continue
                random.Random(f"{op.name}{shape}").shuffle(tls)
                legal = []
                for tl in tls:
                    try:                       # every operand layout must project (composite-axis rule, IR gap)
                        for t in op.inputs:
                            derive_steps(g, op, tl).ins_first[t]
                        for o in op.outputs:
                            for site in ("collective", "owner_acc", "carry"):
                                out_layout(g, tl, o, StepReal("owner", site))
                        legal.append(tl)
                    except Illegal:
                        pass
                for tl in legal[: args.per_op]:
                    sp = derive_steps(g, op, tl)
                    for real in reals(sp):
                        tag = f"{'x'.join(map(str, shape))} {gname} {op.name:10s} {tl.describe():34s} {real.route[:5]}/{real.merge_site[:5]}"
                        ins = {t: RegionCopy(full(g, t), owned(g, sp.ins_first[t], rank)).take(ref[t])
                               .to(torch.float32 if g.tensors[t].dtype == "fp32" else dt).contiguous() for t in op.inputs}
                        outs = {o: torch.zeros(RegionCopy(full(g, o), owned(g, out_layout(g, tl, o, real), rank)).shape,
                                               dtype=(torch.float32 if g.tensors[o].dtype == "fp32" else dt), device="cuda")
                                for o in op.outputs}
                        try:
                            ex = SerialExec(g, op.name, tl, real, rank, pgs, torch.device("cuda", rank),
                                            {t: x.dtype for t, x in ins.items()}, {o: x.dtype for o, x in outs.items()})
                        except (Illegal, NotImplementedError) as e:
                            n_unsup += 1
                            if rank == 0 and os.environ.get("AK_VERBOSE"):
                                print(f"{tag} UNSUPPORTED {e}", flush=True)
                            continue
                        ex.run(ins, outs)
                        torch.cuda.synchronize()
                        worst = 0.0
                        tiles = {o: outs[o].float() for o in op.outputs}
                        lays = {o: out_layout(g, tl, o, real) for o in op.outputs}
                        def pdims(o):
                            return tuple(u for u in g.mesh.names if lays[o].state(u).kind == "P")
                        for o in op.outputs:
                            Pd = pdims(o)
                            if Pd and op.kind != "attention":
                                dist.all_reduce(tiles[o], group=dist.group.WORLD if len(Pd) == len(g.mesh.names) else pgs[Pd])
                        Pd = pdims(op.outputs[0])
                        if Pd and op.kind == "attention":
                            # an (O, lse) partial: gather every member's pair and merge by log-sum-exp
                            pg = dist.group.WORLD if len(Pd) == len(g.mesh.names) else pgs[Pd]
                            n = g.mesh.gsize(Pd)
                            oo, lo = op.outputs
                            go = [torch.empty_like(tiles[oo]) for _ in range(n)]
                            gl = [torch.empty_like(tiles[lo]) for _ in range(n)]
                            dist.all_gather(go, tiles[oo].contiguous(), group=pg)
                            dist.all_gather(gl, tiles[lo].contiguous(), group=pg)
                            mo, ml = torch.zeros_like(go[0]), torch.full_like(gl[0], -float("inf"))
                            for a, b in zip(go, gl):
                                _lse_fold(g, op, mo, ml, a, b)
                            tiles = {oo: mo, lo: ml}
                        for o in op.outputs:
                            lay, tile = lays[o], tiles[o]
                            exp = RegionCopy(full(g, o), owned(g, lay, rank)).take(ref[o]).float()
                            fin = torch.isfinite(exp)
                            err = ((tile - exp).abs()[fin].max() / exp[fin].abs().max().clamp_min(1e-6)).item() if fin.any() else 0.0
                            worst = max(worst, err)
                        e = torch.tensor([worst], device="cuda")
                        dist.all_reduce(e, op=dist.ReduceOp.MAX)
                        ok = e.item() < tol
                        n_ok += ok
                        n_bad += not ok
                        if rank == 0 and (not ok or os.environ.get("AK_VERBOSE")):
                            print(f"{tag} {'OK' if ok else 'FAIL'} {e.item():.1e}", flush=True)
            if rank == 0:
                print(f"-- {'x'.join(map(str, shape))} {gname}: ok {n_ok} fail {n_bad} unsupported {n_unsup}", flush=True)
    if rank == 0:
        print("ALL OK" if n_bad == 0 else f"{n_bad} FAILED", f"(ok {n_ok}, unsupported {n_unsup})", flush=True)
    dist.barrier()
    os._exit(0 if n_bad == 0 else 1)


if __name__ == "__main__":
    main()
