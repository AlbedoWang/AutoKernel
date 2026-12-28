"""Directed NCCL batches. The wire signature preserves each peer's message order."""
from collections import Counter
from math import gcd


def pattern(edges, local_size):
    members = sorted({d for src, dst, _ in edges for d in (src, dst)})
    rank = {d: i for i, d in enumerate(members)}
    hosts = Counter(d // local_size for d in members)
    unit = gcd(*(size for _, _, size in edges))
    pairs = sorted(edges, key=lambda e: e[:2])
    group = "+".join(str(n) for n in hosts.values())
    signature = ",".join(f"{rank[s]}>{rank[d]}*{n // unit}" for s, d, n in pairs)
    sent, received = Counter(), Counter()
    for s, d, size in pairs:
        sent[s] += size
        received[d] += size
    peak = max(max(sent.values()), max(received.values()))
    return f"{group}/{signature}", peak, sent + received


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
