"""Symmetric staging for cross-host decoder exchanges."""
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.distributed as dist

from proto.ir_study.common.cases import WORLD
from proto.ir_study.common.cost import nbytes, pair_payload
from proto.ir_study.common.topology import pair_price, remote


def _exchange_batches(ex, nodes):
    """Combine ready private reductions or independent, retained parameter transfers."""
    from proto.ir_study.common.plan import Merge

    readers = defaultdict(set)
    for j, reads in ex.rp.reads.items():
        for part, _ in reads:
            readers[part].add(j)

    def private(i):
        src, box = ex.rp.reads[i][0]
        others = readers[src] - {i}
        if src.box != box or len(src.buf) != 1 or len(others) != 1:
            return False
        j, = others
        return isinstance(ex.plan.tasks[j], Merge) and ex.rp.base(j) is src

    groups = defaultdict(list)
    for k, node in enumerate(nodes):
        if node["kind"] != "nccl" or len(node["res"]) != 2 or len(node["tasks"]) != 2:
            continue
        ranks = tuple(d for _, d in node["res"])
        if not remote(ranks):
            continue
        op = node["name"].split()[0]
        if k in ex.phase and op == "nccl:all-reduce" and all(private(i) for i in node["tasks"]):
            groups[op, ranks, ex.phase[k], tuple(node["deps"])].append(k)
        elif (k in ex.fetch_phase[0] and not node["deps"] and op in ("nccl:p2p", "nccl:rotation")
              and all(ex.plan.tasks[i].tensor in ex.retained for i in node["tasks"])):
            groups[op, ranks, None, ()].append(k)
    batches = {}
    for (op, _, _, _), ids in groups.items():
        if len(ids) < 2:
            continue
        ids.sort(key=lambda k: nodes[k]["order"])
        js = [j for k in ids for j in nodes[k]["tasks"]]
        size = pair_payload(ex.g, [ex.plan.tasks[j] for j in js])
        price = pair_price(op, size) if size else None
        if not price or price[0] != "nvshmem" or price[1] >= sum(nodes[k]["dur"] for k in ids):
            continue
        for k in ids:
            batches[k] = ids[0], js
    return batches


def layout(g, tasks, nodes, world, layers, repeated):
    # All ranks plan the same offsets. Disjoint pairs can share an offset.
    cursor = [0] * world
    slots = {}
    if layers < 2:
        return slots, 0
    for k, node in enumerate(nodes):
        if k in repeated or node["kind"] != "nccl" or len(node["res"]) != 2:
            continue
        left, right = sorted(d for _, d in node["res"])
        if not remote((left, right)):
            continue
        op = node["name"].split()[0]
        moves = [tasks[j] for j in node["tasks"]]
        if op == "nccl:reduce-scatter":
            # Contracted partial sums share one producer and one scatter of the leading tensor.
            moves = [m for m in moves if m.tensor == moves[0].tensor]
        size = pair_payload(g, moves)
        if not size:
            continue
        price = pair_price(op, size)
        if price is None or price[0] != "nvshmem":
            continue
        stride = (size + 8 + 255) // 256 * 256
        start = max(cursor[left], cursor[right])
        slots[k] = left, right, start, size, stride
        cursor[left] = cursor[right] = start + (4 + layers % 2) * stride
    return slots, max(cursor)


def _input_permutations(ex, layers, base):
    """Equal-sized remote permutations of resident input shards, one send and receive per member."""
    slots = {}
    if ex.world != 2 * WORLD or layers < 2:
        return slots, base
    cursor = [base] * ex.world
    for k, node in enumerate(ex.s1["nodes"]):
        ranks = {d for _, d in node["res"]}
        if (len(ranks) <= 2 or node["deps"] or k not in ex.phase
                or not node["name"].startswith("nccl:p2p ")):
            continue
        moves = [ex.plan.tasks[j] for j in node["tasks"]]
        t = moves[0].tensor
        if (t not in ex.plan.inputs or t in ex.case.params or ex.g.tensors[t].dtype != "bf16"
                or any(m.tensor != t or m.coverage is not None for m in moves)):
            continue
        edges = [m for m in moves if remote((m.src, m.dst))]
        dst = {m.src: m.dst for m in edges}
        if len(edges) != len(ranks) or set(dst) != ranks or set(dst.values()) != ranks:
            continue
        sizes = {nbytes(ex.g, t, m.box) for m in edges}
        if len(sizes) != 1 or not min(sizes):
            continue
        size, = sizes
        stride = (size + 8 + 255) // 256 * 256
        start = max(cursor[d] for d in ranks)
        for d in ranks:
            cursor[d] = start + (4 + layers % 2) * stride
        if ex.rank in ranks:
            slots[k] = dst[ex.rank], start, size, stride
    return slots, max(cursor)


class Exchanges:
    def __init__(self, rank, world, layers, slots, size, permutations):
        import importlib.util
        import sysconfig
        from autokernel.codegen.build import compile_so
        from autokernel.codegen.locations import RT

        site = Path(torch.__file__).resolve().parents[1]
        nv = site / "nvidia/nvshmem"
        binary = compile_so(str(Path(RT) / "efa_rma.cu"), extra=[
            "-rdc=true", "--cudart=shared", f"-I{site}/torch/include",
            f"-I{sysconfig.get_path('include')}", f"-I{nv}/include",
            f"-L{nv}/lib", "-lnvshmem_device", "-l:libnvshmem_host.so.3"])
        spec = importlib.util.spec_from_file_location("ak_efa_rma", binary)
        self.lib = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(self.lib)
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
        self.direct = set()
        self.slots = {k: (a + b - rank, start, n, stride)
                      for k, (a, b, start, n, stride) in slots.items() if rank in (a, b)}
        self.slots.update(permutations)
        if rank == 0:
            print("NVSHMEM local input permutations", len(permutations), flush=True)
            print("NVSHMEM pair groups", len(slots), "bytes per rank", size,
                  "stripes", self.rails, flush=True)

    def slot_index(self, layer):
        # The next bidirectional exchange proves the peer has consumed the previous
        # slot. For permutations both hosts join all local ranks at each layer,
        # so a host cannot advance twice without the other consuming one window.
        # Separate the last and first layers across CUDA graph replays as well.
        return 2 if self.layers % 2 and layer == self.layers - 1 else layer % 2

    def receive(self, k, layer, dtype):
        _, start, size, stride = self.slots[k]
        dst = start + (2 + self.slot_index(layer)) * stride
        return self.arena[dst:dst+size].view(dtype)

    def private_source(self, k, tile):
        # A private producer runs once per window. Both send slots are available
        # for its complete output, including the portion that stays local.
        _, start, _, stride = self.slots[k]
        if tile.nbytes > 2 * stride:
            return None
        self.direct.add(k)
        return self.arena[start:start+tile.nbytes].view(tile.dtype).view(tile.shape)

    def exchange(self, k, layer, chunks):
        peer, start, size, stride = self.slots[k]
        rx = self.receive(k, layer, chunks[0].dtype)
        if k in self.direct:
            tx, = chunks
            if not tx.is_contiguous() or tx.nbytes != size:
                raise ValueError("inconsistent direct NVSHMEM payload")
        else:
            # Initial scheduling may include both current and lookahead sends.
            src = start + (layer % 2) * stride
            tx = self.arena[src:src+size].view(rx.dtype)
            for part, x in zip(tx.split([x.numel() for x in chunks]), chunks, strict=True):
                part.view_as(x).copy_(x)
        self.lib.exchange(tx.data_ptr(), rx.data_ptr(), size, rx.data_ptr() + stride - 8,
                          peer, self.rails, torch.cuda.current_stream().cuda_stream)
        return rx

    def close(self):
        torch.cuda.synchronize()
        self.lib.close(self.arena.data_ptr())


def _reduction_groups(ex):
    """Factor aligned two-host sums into local shards exchanged by fixed peers."""
    from collections import Counter

    groups = {}
    uses = Counter()
    for k, node in enumerate(ex.s1["nodes"]):
        if not node["name"].startswith("nccl:all-reduce "):
            continue
        local = tuple(sorted(d for _, d in node["res"] if d < WORLD))
        if not local or sorted(d - WORLD for _, d in node["res"] if d >= WORLD) != list(local):
            continue
        moves = [ex.plan.tasks[i] for i in node["tasks"]]
        t, box = moves[0].tensor, moves[0].box
        if ex.g.tensors[t].dtype != "bf16" or any((m.tensor, m.box) != (t, box) for m in moves):
            continue
        size = nbytes(ex.g, t, box)
        if size % (2 * len(local)):
            continue
        groups[k] = local, size // len(local)
        uses.update(local)
    # All sums are ordered on one stream. A later exchange with the same peer
    # acknowledges its previous add before either rank can reuse that receive slot.
    # This must also hold across the last and first exchanges of graph replays.
    return groups if all(n >= 2 for n in uses.values()) else {}


def _bind_reductions(exs):
    from proto.ir_study.h100_anchor.execute import _process_group

    rank, world = exs[0].rank, exs[0].world
    slots, size, calls = {}, 0, []
    for plan, ex in enumerate(exs):
        for k, (local, n) in _reduction_groups(ex).items():
            stride = (n + 8 + 255) // 256 * 256
            for d in local:
                slots[plan, k, d] = d, d + WORLD, size, n, stride
            size += 3 * stride
            for start in (0, WORLD):
                ranks = tuple(d + start for d in local)
                pg = _process_group(ranks, world) if len(ranks) > 1 else None
                if rank in ranks:
                    calls.append((ex, k, (plan, k, rank - start), pg))
    if not slots:
        return None
    rma = Exchanges(rank, world, 2, slots, size, {})
    for ex, k, key, pg in calls:
        ex.host_reductions[k] = rma, key, pg
    return rma
