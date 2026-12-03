"""The search space of the block-level prototype.  There is one: every part of it is always on -- the mesh-level MILP
over tilings, residency and transfer realizations (including serial / ring loops and every capability row),
graph-level algebraic rewrites (mesh/saturate.py), fusion windows searched by the general kernel generator with their
kernel-level rewrite variants (kernel/rewrite.py), and subgraph clustering.  The search stops at the block level: a
window or a serial step body that contains an MMA contraction runs as its library kernel and has no generated
candidate (MAX_WINDOW_DOTS, search/serial_cands.py), and there are no persistent programs and no L2 prefetch.  Only
the bounds below shape it; they are fixed constants, not parameters."""

MAX_WINDOW_OPS = 8              # expressions per convex fusion window (search/windows.py)
MAX_WINDOW_DOTS = 0             # MMA contractions per fusion window, a window of one op included: a contraction is a
                                # library kernel, so only contraction-free windows are generated
MAX_REGION_FACTORS = 6          # factors of a connected sum-product region of the graph-level e-graph
MAX_INTERMEDIATE_RATIO = 64     # an e-graph intermediate's bytes over the largest factor of its region
D_MAX = 3                       # segments an asynchronous transfer may be issued ahead of its consumer
STEP_MOVERS = ("ce", "nccl")    # who fetches a serial op's visiting blocks
SERIAL_ROUTES = ("owner", "neighbor")
MERGE_SITES = ("collective", "owner_acc", "carry")
REALIZATIONS = ("lib", "async", "stream_lib", "push_lib")   # library transfers, async windows, chunked-library overlap
