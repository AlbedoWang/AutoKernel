"""The search space.  There is one: every part of it is always on -- the mesh-level MILP over tilings, residency and
transfer realizations (including serial / ring loops and every capability row), graph-level algebraic rewrites
(mesh/saturate.py), kernel-level rewrite variants (kernel/rewrite.py), fusion windows searched by the general kernel
generator, L2 prefetch of resident tensors, persistent programs, and subgraph clustering.  Only the bounds below
shape it; they are fixed constants, not parameters (AutoKernel/CLAUDE.md, hard constraints 1 and 3)."""

MAX_WINDOW_OPS = 8              # expressions per convex fusion window (search/windows.py)
MAX_WINDOW_DOTS = 2             # MMA contractions per fusion window: the kernel-level enumeration grows with every
                                # contraction; graph-level rewrites, not one fused expression, carry multi-contraction
                                # algebra such as absorption
MAX_REGION_FACTORS = 6          # factors of a connected sum-product region of the graph-level e-graph
MAX_INTERMEDIATE_RATIO = 64     # an e-graph intermediate's bytes over the largest factor of its region
D_MAX = 3                       # segments an asynchronous transfer may be issued ahead of its consumer
STEP_MOVERS = ("ce", "nccl")    # who fetches a serial op's visiting blocks
SERIAL_ROUTES = ("owner", "neighbor")
MERGE_SITES = ("collective", "owner_acc", "carry")
REALIZATIONS = ("lib", "async", "stream_lib", "push_lib")   # library transfers, async windows, chunked-library overlap
