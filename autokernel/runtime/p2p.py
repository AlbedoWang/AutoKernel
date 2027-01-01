"""Execution of directed NCCL batches in global Move order."""


def exchange(pg, rank, messages):
    """All ranks in this connected component issue one batch in the same global Move order."""
    import torch
    import torch.distributed as dist

    ops = []
    for src, dst, buf in sorted(messages, key=lambda m: m[:2]):
        op, peer = (dist.isend, dst) if src == rank else (dist.irecv, src)
        ops.append(dist.P2POp(op, buf.view(-1).view(torch.uint8), peer, pg))
    for work in dist.batch_isend_irecv(ops):
        work.wait()
