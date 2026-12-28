"""Symmetric staging for two-way, cross-host decoder exchanges."""
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.distributed as dist

from proto.ir_study.common.cost import nbytes
from proto.ir_study.common.topology import remote


def layout(g, tasks, nodes, world, layers, repeated):
    # All ranks plan the same offsets. Disjoint pairs can share an offset.
    cursor = [0] * world
    slots = {}
    if layers < 2:
        return slots, 0
    for k, node in enumerate(nodes):
        if k in repeated or node["name"].split()[0] != "nccl:rotation":
            continue
        pair = sorted(d for _, d in node["res"])
        if len(pair) != 2 or not remote(pair):
            continue
        moves = [tasks[j] for j in node["tasks"]]
        if any(sorted((m.src, m.dst)) != pair for m in moves):
            continue
        left, right = pair
        def payload(rank):
            return [(m.tensor, nbytes(g, m.tensor, m.box)) for m in moves if m.src == rank]
        parts = payload(left)
        if not parts or parts != payload(right):
            continue
        size = sum(n for _, n in parts)
        stride = (size + 8 + 255) // 256 * 256
        start = max(cursor[left], cursor[right])
        slots[k] = left, right, start, size, stride
        cursor[left] = cursor[right] = start + (4 + layers % 2) * stride
    return slots, max(cursor)


class Exchanges:
    def __init__(self, rank, world, layers, slots, size):
        from torch.utils.cpp_extension import CUDA_HOME, load
        nv = Path(torch.__file__).resolve().parents[1] / "nvidia/nvshmem"
        source = Path(__file__).resolve().parents[3] / "autokernel/codegen/rt/efa_rma.cpp"
        self.lib = load("ak_efa_rma", [str(source)],
                        extra_include_paths=[f"{nv}/include", f"{CUDA_HOME}/include",
                                             f"{CUDA_HOME}/include/cccl"],
                        extra_ldflags=[f"-L{nv}/lib", "-l:libnvshmem_host.so.3",
                                       f"-L{CUDA_HOME}/lib64", "-lcudart"])
        devices = len(list(Path("/sys/class/infiniband").iterdir()))
        count = torch.tensor(max(1, devices // torch.cuda.device_count()), device="cuda")
        dist.all_reduce(count, op=dist.ReduceOp.MIN)
        self.rails = count.item()
        uid = [self.lib.unique_id() if rank == 0 else None]
        dist.broadcast_object_list(uid, src=0)
        ptr = self.lib.init(rank, world, uid[0], size)
        buf = SimpleNamespace(__cuda_array_interface__={
            "shape": (size,), "typestr": "|u1", "data": (ptr, False), "version": 3})
        self.arena = torch.as_tensor(buf, device="cuda")
        if self.arena.data_ptr() != ptr:
            raise RuntimeError("symmetric heap was copied")
        self.layers = layers
        self.slots = {k: (a + b - rank, start, n, stride)
                      for k, (a, b, start, n, stride) in slots.items() if rank in (a, b)}
        if rank == 0:
            print("NVSHMEM rotation groups", len(slots), "bytes per rank", size,
                  "stripes", self.rails, flush=True)

    def exchange(self, k, layer, chunks):
        peer, start, size, stride = self.slots[k]
        # The next bidirectional exchange proves the peer has consumed the previous
        # slot. Also separate the last and first layers across CUDA graph replays.
        index = 2 if self.layers % 2 and layer == self.layers - 1 else layer % 2
        # The first scheduling window can issue both current and lookahead sends.
        src = start + (layer % 2) * stride
        dst = start + (2 + index) * stride
        tx = self.arena[src:src+size].view(chunks[0].dtype)
        rx = self.arena[dst:dst+size].view(tx.dtype)
        for part, x in zip(tx.split([x.numel() for x in chunks]), chunks, strict=True):
            part.view_as(x).copy_(x)
        self.lib.exchange(tx.data_ptr(), rx.data_ptr(), size, rx.data_ptr() + stride - 8,
                          peer, self.rails, torch.cuda.current_stream().cuda_stream)
        return rx

    def close(self):
        torch.cuda.synchronize()
        self.lib.close(self.arena.data_ptr())
