"""Switches of the search space.  FULL is the whole space; BASE turns off the mesh-level serial loops and the general
generator (the space without ring / streamed ops, with consecutive fusion windows); every switch can be turned off on
its own (ablations)."""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Space:
    serial: bool = True                    # mesh-level serial loops (ring / streamed ops)
    serial_chunks: tuple = (1, 2, 4)
    step_movers: tuple = ("ce", "nccl")    # who fetches a serial op's visiting blocks
    serial_routes: tuple = ("owner", "neighbor")
    merge_sites: tuple = ("collective", "owner_acc", "carry")
    prune_serial: bool = True              # skip a serial candidate whose compute alone is not below the best non-serial
                                           # price of the op plus the transfers its steps absorb (sound under the model)
    general_engine: bool = True            # every legal kernel plan is executable by the general generator
    windows: str = "consecutive"           # consecutive (runs of ops in segment order) | convex (search/windows.py)
    max_window_ops: int = 8                # None: unbounded
    max_window_dots: int = 2               # MMA contractions per fusion window (None: unbounded -- the kernel-level
                                           # enumeration grows with every contraction; graph-level rewrites, not one
                                           # fused expression, carry the multi-contraction algebra such as absorption)
    caps_off: tuple = ()                   # capability rows turned off, by mode (search/caps.py: mc, mcrs, mcst, rfold, ...)
    rewrites: bool = True                  # graph-level rewrites (mesh/egraph.py: contraction order, direct sums, static
                                           # distribution and residents); off: the specification's own cuts only
    max_region_factors: int = 6            # connected sum-product regions for graph-level extraction
    max_intermediate_ratio: int = 64       # intermediate bytes / largest leaf bytes in that region


BASE = Space(serial=False, general_engine=False)
FULL = Space()
