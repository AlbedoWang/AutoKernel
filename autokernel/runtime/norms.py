"""Squared error and reference norms of a checked output (host-side; no CUDA or Triton imports, so CPU tools use it)."""
import math

import torch


def check_norms(part, ref):
    """(||part - ref||^2, ||ref||^2); positions where both are the same infinity count as equal, any other non-finite
    difference makes the error infinite"""
    diff = part - ref
    if not torch.isfinite(diff).all():
        same_inf = torch.isinf(ref) & (part == ref)
        diff.masked_fill_(same_inf, 0)
        if not torch.isfinite(diff).all():
            return math.inf, 0.0
        ref = ref.masked_fill(same_inf, 0)
    return float(diff.norm() ** 2), float(ref.norm() ** 2)
