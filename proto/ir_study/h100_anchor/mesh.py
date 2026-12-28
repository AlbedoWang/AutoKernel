import os
import socket

import torch.distributed as dist

from autokernel.runtime.sync import Symm
from proto.ir_study.common.cases import WORLD
from proto.ir_study.h100_anchor.execute import _process_group


class LocalSymm(Symm):
    def _global(self, storage):
        mine, peers, *rest = storage
        offset = dist.get_rank() - self.rank
        return (mine, {offset + d: x for d, x in peers.items()}, *rest)

    def tensor(self, shape, dtype, multicast=False):
        return self._global(super().tensor(shape, dtype, multicast))

    def flags(self, n):
        return self._global(super().flags(n))


def symmetric_group():
    world = dist.get_world_size()
    local = int(os.environ["LOCAL_WORLD_SIZE"])
    rank = dist.get_rank()
    if local == world and world <= WORLD:
        return Symm()
    if local != WORLD or world != 2 * WORLD:
        raise ValueError(("unsupported host topology", world, local))
    hosts = [None] * world
    dist.all_gather_object(hosts, socket.gethostname())
    for first in range(0, world, local):
        group = range(first, first + local)
        pg = _process_group(group, world)
        if rank in group:
            if list(group) != [d for d, h in enumerate(hosts) if h == hosts[rank]]:
                raise ValueError(("noncontiguous hosts", hosts))
            local_pg = pg
    return LocalSymm(local_pg)
