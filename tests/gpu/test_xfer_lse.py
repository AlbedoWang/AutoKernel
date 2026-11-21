"""Coupled lse merges on 1-D and 2-D meshes (runtime/xfer.XferExec with the statistic's source). Every rank holds
a normalized attention-output partial O_q (s, h, d) and its statistic L_q (s, h) over the partial group; the merged
global output is O = sum_q exp(L_q - L) O_q with L = logsumexp_q L_q (computed densely here), and every rank's
destination tile must equal its region.  The statistic alone (L) folds as a log-sum-exp.
usage: torchrun --nproc_per_node=8 -m tests.gpu.test_xfer_lse"""
import json
import os

import torch  # noqa: E402
import torch.distributed as dist  # noqa: E402

from autokernel.mesh.ir import Layout, P, R, S  # noqa: E402
from autokernel.mesh.regions import full, owned  # noqa: E402
from autokernel.mesh.frag import frag_from_json, frag_to_json, xfer_frag  # noqa: E402
from autokernel.mesh.schedule import Realization, order  # noqa: E402
from autokernel.runtime.xfer import RegionCopy, XferExec, groups  # noqa: E402
from autokernel.workloads.transformer_layer import build  # noqa: E402


def cases(names):
    a = names[0]

    def lay(t, **st):
        return Layout(t, "mesh", tuple((u, st.get(u, R)) for u in names))
    lse = P("lse")
    if len(names) == 1:
        return [
            ("lse_to_R", {a: lse}, {}),
            ("lse_to_S", {a: lse}, {a: S("s")}),
            ("lse_to_H", {a: lse}, {a: S("h")}),
        ], lay
    b = names[1]
    return [
        ("b_lse_to_R", dict(**{a: S("h"), b: lse}), dict()),
        ("b_lse_to_S", dict(**{a: S("h"), b: lse}), dict(**{b: S("h")})),
        ("a_lse_to_S", dict(**{a: lse, b: S("s")}), dict(**{a: S("s"), b: S("s")})),
        ("ab_lse_to_R", dict(**{a: lse, b: lse}), dict()),
        ("ab_lse_to_S", dict(**{a: lse, b: lse}), dict(**{a: S("s"), b: S("h")})),
        ("b_lse_to_D", dict(**{a: S("h"), b: lse}), dict(**{b: S("d")})),
        ("D_lse_to_R", dict(**{a: S("d"), b: lse}), dict()),
        ("D_lse_to_SH", dict(**{a: S("d"), b: lse}), dict(**{a: S("s"), b: S("h")})),
    ], lay


def main():
    rank, world = int(os.environ["RANK"]), int(os.environ["WORLD_SIZE"])
    torch.cuda.set_device(rank)
    from autokernel.runtime.nccl_env import configure_nccl; configure_nccl()  # noqa: E702 (before NCCL init)
    dist.init_process_group("nccl", device_id=torch.device("cuda", rank))
    bad = 0
    for shape in ((8,), (2, 4), (4, 2)):
        g = build(L=1, M=64, e=32, h=8, d=4, f=64, mesh=tuple(zip(("a", "b"), shape)))
        seq = order(g)
        phases = [g.op_by_name(n).phase for n in seq]
        producer = seq.index(g.producer("O_0").name)
        consumers = [seq.index(o.name) for o in g.consumers("O_0")]
        groups(g.mesh, rank)
        names = g.mesh.names
        cs, lay = cases(names)
        for name, s_st, d_st in cs:
            srcO, dstO = lay("O_0", **s_st), lay("O_0", **d_st)
            # A shard of d partitions O only: its log-sum-exp statistic has axes (s, h).
            def stat(st):
                return {u: v for u, v in st.items() if not (v.kind == "S" and v.axis == "d")}
            srcL, dstL = lay("L_0", **stat(s_st)), lay("L_0", **stat(d_st))

            def rep(q, layout):
                c = list(g.mesh.coords(q))
                for i, u in enumerate(names):
                    if layout.state(u).kind == "R":
                        c[i] = 0
                return g.mesh.rank(tuple(c))
            gO = [torch.randn(64, 8, 4, generator=torch.Generator().manual_seed(100 + rep(q, srcO))).cuda() for q in range(world)]
            gL = [3 * torch.randn(64, 8, generator=torch.Generator().manual_seed(500 + rep(q, srcL))).cuda() for q in range(world)]
            # dense reference: each distinct partial counts on the region it holds (-inf elsewhere)
            Ls, Os, OLs = [], [], []
            for q in range(world):
                lq = torch.full((64, 8), -float("inf"), device="cuda")
                oq = torch.zeros(64, 8, 4, device="cuda")
                olq = torch.full_like(oq, -float("inf"))
                rl, ro = RegionCopy(full(g, "L_0"), owned(g, srcL, q)), RegionCopy(full(g, "O_0"), owned(g, srcO, q))
                if rep(q, srcL) == q:
                    rl.put(lq, rl.take(gL[q]))
                    Ls.append(lq)
                if rep(q, srcO) == q:
                    ro.put(oq, ro.take(gO[q]))
                    ro.put(olq, rl.take(gL[q])[..., None].expand(ro.shape))
                    Os.append(oq)
                    OLs.append(olq)
            Ls, Os, OLs = torch.stack(Ls), torch.stack(Os), torch.stack(OLs)
            Lm = torch.logsumexp(Ls, 0)
            Om = (torch.softmax(OLs, 0) * Os).sum(0)
            so = RegionCopy(full(g, "O_0"), owned(g, srcO, rank)).take(gO[rank]).to(torch.bfloat16).contiguous()
            sl = RegionCopy(full(g, "L_0"), owned(g, srcL, rank)).take(gL[rank]).contiguous()
            do = torch.empty(RegionCopy(full(g, "O_0"), owned(g, dstO, rank)).shape, device="cuda", dtype=torch.bfloat16)
            dl = torch.empty(RegionCopy(full(g, "L_0"), owned(g, dstL, rank)).shape, device="cuda")
            fo = xfer_frag(g, "O_0", srcO, dstO, Realization(), producer, consumers, phases)
            fl = xfer_frag(g, "L_0", srcL, dstL, Realization(), producer, consumers, phases)
            fo = frag_from_json(json.loads(json.dumps(frag_to_json(fo), sort_keys=True)))
            fl = frag_from_json(json.loads(json.dumps(frag_to_json(fl), sort_keys=True)))
            assert fo.ins[1].layout == srcL, "the coupled statistic port must match the actual input shard"
            to, tl = dict(fo.body.args)["transfer"], dict(fl.body.args)["transfer"]
            XferExec(g, to, rank).run(so, do, sl)
            XferExec(g, tl, rank).run(sl, dl)
            eo = (do.float() - RegionCopy(full(g, "O_0"), owned(g, dstO, rank)).take(Om)).abs().max().item()
            el = (dl - RegionCopy(full(g, "L_0"), owned(g, dstL, rank)).take(Lm)).abs().max().item()
            e = torch.tensor([eo, el], device="cuda")
            dist.all_reduce(e, op=dist.ReduceOp.MAX)
            ok = e[0].item() < 3e-2 and e[1].item() < 1e-4
            bad += not ok
            if rank == 0:
                print(f"{'x'.join(map(str, shape))} {name:12s} O {e[0].item():.1e} L {e[1].item():.1e} {'OK' if ok else 'FAIL'}",
                      flush=True)
    if rank == 0:
        print("ALL OK" if bad == 0 else f"{bad} FAILED", flush=True)
    dist.barrier()
    os._exit(0 if bad == 0 else 1)


if __name__ == "__main__":
    main()
