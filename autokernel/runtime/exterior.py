"""Bind the non-repeated regions to typed device storage."""
import torch

from autokernel.compiler.physical.exterior import typed_storage
from autokernel.runtime.executor import Executor


class Exterior(Executor):
    def allocate(self, symm):
        self.typed, sizes, partials = typed_storage(self.physical)
        self.buffers = {}
        for dtype, size in sizes.items():
            self.buffers[dtype] = symm.tensor((size,), torch.uint8)
            self.buffers[dtype][0].fill_(255)
        self.bind(*symm.tensor((partials,), torch.uint8), symm)

    def tensor(self, tl, dev):
        if id(tl) not in self.typed:
            return super().tensor(tl, dev)
        local, peers = self.buffers[tl.dtype]
        base = local if dev == self.rank else peers[dev]
        return base.narrow(0, self.typed[id(tl)], tl.nbytes).view(tl.dtype).view(tl.shape)
