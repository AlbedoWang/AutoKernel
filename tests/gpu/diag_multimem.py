"""Check the multicast instructions the elementwise generator emits (codegen/skeletons/ew.py) on this machine: every
rank fills its copy with rank + 1; a multimem.ld_reduce read must give sum_r (r + 1) everywhere; a multimem.st of rank
r's block must land in every rank's copy.  Also through the interpreter's path: an offset inside a larger symmetric
tensor (the multicast address + the buffer's arena offset).
usage: torchrun --nproc_per_node=8 -m tests.gpu.diag_multimem"""
import os

import torch
import torch.distributed as dist


def main():
    rank = int(os.environ["RANK"])
    torch.cuda.set_device(rank)
    dist.init_process_group("nccl", device_id=torch.device("cuda", rank))
    import torch.distributed._symmetric_memory as symm_mem
    from autokernel.tools.profile_movers import _kernels
    L = _kernels()
    gn = dist.group.WORLD.group_name
    W = dist.get_world_size()
    want = sum(r + 1 for r in range(W))
    for off_el in (0, 4096, 12288):                 # a buffer at an offset inside the symmetric tensor
        n_el = 1 << 16
        x = symm_mem.empty(off_el + n_el, dtype=torch.bfloat16, device="cuda")
        h = symm_mem.rendezvous(x, gn)
        x.fill_(float(rank + 1))
        dist.barrier()
        torch.cuda.synchronize()
        out = torch.empty(n_el, dtype=torch.bfloat16, device="cuda")
        rc = L.ak_mcb_red_launch(h.multicast_ptr + off_el * 2, out.data_ptr(), n_el // 8, 132, 512, torch.cuda.current_stream().cuda_stream)
        torch.cuda.synchronize()
        ok_red = bool((out.float() == want).all())
        # store: rank r writes block r of a W-block region at the offset
        y = symm_mem.empty(off_el + W * n_el, dtype=torch.bfloat16, device="cuda")
        hy = symm_mem.rendezvous(y, gn)
        y.zero_()
        dist.barrier()
        src = torch.full((n_el,), float(rank + 1), dtype=torch.bfloat16, device="cuda")
        rc2 = L.ak_mcb_st_launch(src.data_ptr(), hy.multicast_ptr + (off_el + rank * n_el) * 2, n_el // 8, 132, 512,
                                 torch.cuda.current_stream().cuda_stream)
        torch.cuda.synchronize()
        dist.barrier()
        blocks = y[off_el:].view(W, n_el).float()
        ok_st = all(bool((blocks[r] == r + 1).all()) for r in range(W))
        res = torch.tensor([ok_red, ok_st], dtype=torch.int32, device="cuda")
        dist.all_reduce(res, op=dist.ReduceOp.MIN)
        if rank == 0:
            print(f"offset {off_el:6d} el: rc {rc},{rc2}  ld_reduce sum ok {bool(res[0])} (got {out[:4].tolist()}, want {want})  "
                  f"st ok {bool(res[1])}", flush=True)
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
