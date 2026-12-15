"""T0.4 CPU-only preparation v2 (no GPU) for the redesigned arms (one sequence split over the 8 ranks; Ulysses CP):
every arm of probe.ARMS constructed by probe.construct -- the same code the GPU probe runs -- on a fake process group
of 8 ranks (torch.testing fake_pg), from the view of each rank listed below; nothing executed on a device.
Reports per arm: the mesh, the inner-attention class every layer got (ContextParallelTransform's result), each
parameter's placements and local shape, the resident parameter bytes per rank (must equal 1/8 of the 4 layers' bf16
bytes), the token block of X0 a rank holds and its RoPE positions (probe.main's layout), and the per-rank heads
around attention after TP and the Ulysses all-to-all.
usage: CUDA_VISIBLE_DEVICES= python prep_cpu_v2.py OUT.json   (titan_env; cwd = this directory)"""
import json
import sys
import traceback

import torch
import torch.distributed as dist
from torch.testing._internal.distributed.fake_pg import FakeStore

import probe

SEQ, WORLD = 16384, 8


def main(out, ranks=(0, 5)):
    rec = dict(torch=torch.__version__, seq=SEQ, arms={})
    for rank in ranks:
        dist.init_process_group("fake", rank=rank, world_size=WORLD, store=FakeStore())
        for arm, a in probe.ARMS.items():
            for prefetch in (("explicit", "implicit") if a["impl"] == "fsdp2" and a["cp"] > 1 else ("explicit",)):
                key = f"{arm}/{prefetch}/rank{rank}"
                row = {}
                try:
                    model, cfg, ctx = probe.construct(arm, SEQ, prefetch)
                    params = {}
                    for n, p in model.named_parameters():
                        loc = p.to_local() if hasattr(p, "to_local") else p
                        params[n] = dict(shape=list(p.shape), local=list(loc.shape),
                                         placements=[str(x) for x in getattr(p, "placements", ())],
                                         mesh=list(getattr(getattr(p, "device_mesh", None), "mesh_dim_names", None)
                                                   or []))
                    full = sum(p.numel() for p in model.parameters()) * 2
                    resident = sum((p.to_local() if hasattr(p, "to_local") else p).numel() * 2
                                   for p in model.parameters())
                    att = cfg.layers[0].attention
                    tp, cp = a["tp"], a["cp"]
                    n = SEQ // WORLD
                    c, m = rank // tp, SEQ // cp
                    meshes = {}
                    for dim in ("fsdp", "cp", "tp"):
                        try:
                            mesh = ctx.get_mesh(dim)
                            meshes[dim] = mesh.mesh.tolist() if mesh is not None else None
                        except Exception as e:                       # noqa: BLE001 -- recorded
                            meshes[dim] = f"{type(e).__name__}"
                    row.update(ok=True, model=type(model).__qualname__,
                               inner_attention=sorted({type(l.attention.inner_attention).__qualname__
                                                       for l in model.layers.values()}),
                               sdpa_backends=list(att.inner_attention.sdpa_backends),
                               meshes=meshes, full_param_bytes=full, resident_bytes_per_rank=resident,
                               resident_fraction=resident / full,
                               tokens=[rank * n, (rank + 1) * n], rope_positions=[c * m, (c + 1) * m],
                               heads_after_tp=dict(q=att.n_heads // tp, kv=att.n_kv_heads // tp),
                               heads_in_fa3=dict(q=att.n_heads // tp // cp,
                                                 kv=max(att.n_kv_heads // tp, cp) // cp),
                               params=params)
                    del model
                except Exception as e:                                # noqa: BLE001 -- recorded
                    row.update(ok=False, error=f"{type(e).__name__}: {e}", trace=traceback.format_exc()[-3000:])
                rec["arms"][key] = row
                print(key, "ok" if row["ok"] else row["error"][:400],
                      *( [f"resident {row['resident_bytes_per_rank'] / 2**20:.0f} MiB = "
                          f"{row['resident_fraction']:.4f} of {row['full_param_bytes'] / 2**30:.2f} GiB",
                          row["inner_attention"], row["meshes"], "tokens", row["tokens"], "rope", row["rope_positions"],
                          "fa3 heads", row["heads_in_fa3"]] if row["ok"] else []), flush=True)
        dist.destroy_process_group()
    json.dump(rec, open(out, "w"), indent=1)


if __name__ == "__main__":
    main(sys.argv[1])
