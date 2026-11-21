"""Block-level transfers on 2-D meshes executed by runtime/xfer.XferExec (NCCL over subgroups) -- every
rank's destination tile equals the global tensor's region (partial sources: the sum of the ranks' partials).
usage: torchrun --nproc_per_node=8 -m tests.gpu.test_xfer_nd"""
import os

import torch  # noqa: E402
import torch.distributed as dist  # noqa: E402

from autokernel.mesh.ir import Dist, Layout, P, R, S, ZIGZAG  # noqa: E402
from autokernel.mesh.regions import full, owned  # noqa: E402
from autokernel.mesh.transfer import derive_transfer  # noqa: E402
from autokernel.runtime.xfer import RegionCopy, XferExec, groups, local_tile_nd  # noqa: E402
from autokernel.workloads.transformer_layer import build  # noqa: E402


def cases(names):
    a, b = names

    def L(**st):
        return Layout("O_0", "mesh", tuple((u, st.get(u, R)) for u in names))
    rot = Dist("block", rot=3)
    return [
        ("all_gather", L(**{a: S("s"), b: S("s")}), L()),
        ("reduce_scatter", L(**{a: P(), b: P()}), L(**{a: S("s"), b: S("s")})),
        ("all_to_all", L(**{a: S("h"), b: S("h")}), L(**{a: S("s"), b: S("s")})),
        ("all_reduce_b", L(**{b: P()}), L()),
        ("cross_dim", L(**{a: S("s")}), L(**{b: S("s")})),
        ("shift", L(**{a: S("s"), b: S("s")}), L(**{a: S("s", rot), b: S("s", rot)})),
        ("subgroup_ag_b", L(**{a: S("s"), b: S("h")}), L(**{a: S("s")})),
        ("subgroup_ag_a", L(**{a: S("h"), b: S("s")}), L(**{b: S("s")})),
        ("slice", L(), L(**{b: S("h")})),
        ("rs_b", L(**{a: S("s"), b: P()}), L(**{a: S("s"), b: S("s")})),
        ("permute_zz", L(**{a: S("s"), b: S("s")}), L(**{a: S("s", ZIGZAG), b: S("s", ZIGZAG)})),
        ("seq_into_tp", L(**{a: S("s"), b: S("s")}), L(**{a: S("s"), b: S("h")})),
        ("partial_general", L(**{a: P(), b: S("h")}), L(**{a: S("s"), b: S("s")})),
    ]


def main():
    rank, world = int(os.environ["RANK"]), int(os.environ["WORLD_SIZE"])
    torch.cuda.set_device(rank)
    from autokernel.runtime.nccl_env import configure_nccl; configure_nccl()  # noqa: E702 (before NCCL init)
    dist.init_process_group("nccl", device_id=torch.device("cuda", rank))
    bad = 0
    for shape in ((2, 4), (4, 2)):
        g = build(L=1, M=64, e=32, h=8, d=4, f=64, mesh=(("a", shape[0]), ("b", shape[1])))
        groups(g.mesh, rank)
        gen = torch.Generator().manual_seed(0)
        X = torch.randn(64, 8, 4, generator=gen).cuda()                       # O_0 is (s, h, d)
        for name, src, dst in cases(g.mesh.names):
            tr = derive_transfer(g, "O_0", src, dst)
            Pd = [u for u, st in src.per_unit if st.kind == "P"]
            if Pd:
                # rank r's partial: a distinct random tensor; the expected result is the sum over the partial group
                # replicas along R dims hold the same partial: seed by the rank with its R coordinates zeroed
                names = g.mesh.names
                Rd = [names.index(u) for u, st in src.per_unit if st.kind == "R"]

                def rep(q):
                    c = list(g.mesh.coords(q))
                    for i in Rd:
                        c[i] = 0
                    return g.mesh.rank(tuple(c))
                parts = [torch.randn(64, 8, 4, generator=torch.Generator().manual_seed(100 + rep(q))).cuda() for q in range(world)]
                srct = RegionCopy(full(g, "O_0"), owned(g, src, rank)).take(parts[rank]).contiguous()
                # the merged global tensor: every distinct partial added over the region it holds
                expect_full = torch.zeros_like(X)
                for q in range(world):
                    if rep(q) != q:
                        continue
                    rc = RegionCopy(full(g, "O_0"), owned(g, src, q))
                    rc.put(expect_full, rc.take(parts[q]), add=True)
            else:
                srct = local_tile_nd(g, "O_0", X, src, rank)
                expect_full = X
            dstt = torch.empty(RegionCopy(full(g, "O_0"), owned(g, dst, rank)).shape, device="cuda")
            XferExec(g, tr, rank).run(srct, dstt)
            exp = RegionCopy(full(g, "O_0"), owned(g, dst, rank)).take(expect_full)
            err = (dstt - exp).abs().max().item()
            e = torch.tensor([err], device="cuda")
            dist.all_reduce(e, op=dist.ReduceOp.MAX)
            ok = e.item() < 1e-5
            bad += not ok
            if rank == 0:
                print(f"{'x'.join(map(str, shape))} {name:16s} {tr.describe():26s} {'OK' if ok else 'FAIL'} {e.item():.1e}", flush=True)
    if rank == 0:
        print("ALL OK" if bad == 0 else f"{bad} FAILED", flush=True)
    dist.barrier()
    os._exit(0 if bad == 0 else 1)


if __name__ == "__main__":
    main()
