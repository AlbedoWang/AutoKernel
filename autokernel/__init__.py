"""AutoKernel.  Library leaves are libraries only: the hand-written Triton templates (runtime/triton/) are not part
of the space (set before any pricing module loads)."""
import os

os.environ.setdefault("AK_LIB_ONLY", "1")

# CUDA lazy module loading deadlocks with kernels that wait on peers (a module loaded on one stream waits for a kernel
# spinning on another -- found as intermittent hangs of CE-push serial ops and in the in-kernel ring soak): load eagerly.
# Read when CUDA initializes, i.e. after `import torch` but before the first CUDA call.
os.environ.setdefault("CUDA_MODULE_LOADING", "EAGER")
