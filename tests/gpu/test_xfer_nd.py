"""Serialized block transfers on 1-D and 2-D meshes executed by runtime/xfer.XferExec -- every
rank's destination tile equals the global tensor's region (partial sources: sum or max of the ranks' partials).
usage: torchrun --nproc_per_node=8 -m tests.gpu.test_xfer_nd"""
from dataclasses import replace
import json
import os

import torch  # noqa: E402
import torch.distributed as dist  # noqa: E402

from autokernel.mesh.ir import Dist, Layout, P, R, S, ZIGZAG  # noqa: E402
from autokernel.mesh.regions import full, owned  # noqa: E402
from autokernel.mesh.transfer import derive_transfer  # noqa: E402
from autokernel.runtime.xfer import RegionCopy, XferExec, groups, local_tile_nd  # noqa: E402
from autokernel.search.export import transfer_from_json, transfer_to_json  # noqa: E402
from autokernel.workloads.transformer_layer import build  # noqa: E402


def cases(names):
    a = names[0]

    def L(**st):
        return Layout("O_0", "mesh", tuple((u, st.get(u, R)) for u in names))
    rot = Dist("block", rot=3)
    if len(names) == 1:
        return [
            ("all_gather", L(**{a: S("s")}), L()),
            ("reduce_scatter", L(**{a: P()}), L(**{a: S("s")})),
            ("all_to_all", L(**{a: S("h")}), L(**{a: S("s")})),
            ("all_reduce", L(**{a: P()}), L()),
            ("shift", L(**{a: S("s")}), L(**{a: S("s", rot)})),
            ("rotated_ag", L(**{a: S("s", rot)}), L()),
            ("slice", L(), L(**{a: S("h")})),
            ("permute_zz", L(**{a: S("s")}), L(**{a: S("s", ZIGZAG)})),
            ("embed", L(), L(**{a: P()})),
            ("max_ar", L(**{a: P("max")}), L()),
            ("max_rs", L(**{a: P("max")}), L(**{a: S("s")})),
            ("max_rs_rot", L(**{a: P("max")}), L(**{a: S("s", rot)})),
        ]
    b = names[1]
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
        ("max_ar", L(**{a: P("max"), b: P("max")}), L()),
        ("max_rs", L(**{a: S("s"), b: P("max")}), L(**{a: S("s"), b: S("s")})),
        ("max_general", L(**{a: P("max"), b: S("h")}), L(**{a: S("s"), b: S("s")})),
        ("embed_gather", L(**{a: S("s")}), L(**{b: P()})),
    ]


def main():
    rank, world = int(os.environ["RANK"]), int(os.environ["WORLD_SIZE"])
    torch.cuda.set_device(rank)
    from autokernel.runtime.nccl_env import configure_nccl; configure_nccl()  # noqa: E702 (before NCCL init)
    dist.init_process_group("nccl", device_id=torch.device("cuda", rank))
    bad = 0
    for shape in ((8,), (2, 4), (4, 2)):
        g = build(L=1, M=64, e=32, h=8, d=4, f=64, mesh=tuple(zip(("a", "b"), shape)))
        g.tensors["O_0"] = replace(g.tensors["O_0"], dtype="fp32")  # the existing transfer inputs below are fp32
        groups(g.mesh, rank)
        gen = torch.Generator().manual_seed(0)
        X = torch.randn(64, 8, 4, generator=gen).cuda()                       # O_0 is (s, h, d)
        for name, src, dst in cases(g.mesh.names):
            tr = transfer_from_json(json.loads(json.dumps(transfer_to_json(derive_transfer(g, "O_0", src, dst)))))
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
                # Dense CUDA reference: mask each partial to its owned region, then reduce the stack.
                contributions = []
                for q in range(world):
                    if rep(q) != q:
                        continue
                    rc = RegionCopy(full(g, "O_0"), owned(g, src, q))
                    contribution = torch.full_like(X, -float("inf")) if tr.merge == "max" else torch.zeros_like(X)
                    rc.put(contribution, rc.take(parts[q]))
                    contributions.append(contribution)
                stacked = torch.stack(contributions)
                expect_full = stacked.amax(0) if tr.merge == "max" else stacked.sum(0)
            else:
                srct = local_tile_nd(g, "O_0", X, src, rank)
                expect_full = X
            dstt = torch.empty(RegionCopy(full(g, "O_0"), owned(g, dst, rank)).shape, device="cuda")
            outputs = []
            if tr.identity and (tr.pattern == "slice" or tr.embed):
                from autokernel.mesh.frag import frag_from_json, frag_to_json, xfer_frag
                from autokernel.mesh.schedule import Realization, order
                seq = order(g)
                for real in ("ident", "lib"):
                    frag = xfer_frag(g, "O_0", src, dst, Realization(real), seq.index("attn_0"),
                                     (seq.index("wo_0"),), ["fwd"] * len(seq))
                    frag = frag_from_json(json.loads(json.dumps(frag_to_json(frag))))
                    args = dict(frag.body.args)
                    storage = {name: torch.zeros(shape, dtype={"fp32": torch.float32, "bf16": torch.bfloat16}[dtype], device=srct.device)
                               for name, shape, dtype, _ in args["allocations"]}
                    desc = args["views"][rank]
                    if desc["zero"]:
                        value = storage["view:zero" if real == "ident" else "dst"]
                    elif desc["region"]:
                        value = RegionCopy(spec=desc["region"]).take(srct, out=storage.get("dst"))
                    else:
                        value = storage["dst"].copy_(srct) if real == "lib" else srct
                    outputs.append(value)
            else:
                XferExec(g, tr, rank).run(srct, dstt)
                outputs.append(dstt)
            exp = RegionCopy(full(g, "O_0"), owned(g, dst, rank)).take(expect_full)
            if any(g.mesh.coord(rank, u) != 0 for u in tr.embed):
                exp = torch.zeros_like(exp)
            err = max((value - exp).abs().max().item() for value in outputs)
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
