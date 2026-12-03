Headers of CUTLASS 4.2.1 `examples/88_hopper_fmha` (collective/, kernel/; BSD-3-Clause, license headers kept), unchanged.
The general engine's T6 tile on the FMHA collective (codegen/fmha.py, rt/ak_fmha_tile.cuh) includes them, so a kernel
does not depend on the CUTLASS checkout carrying the examples directory (they compile against CUTLASS 3.9 / 4.x cores).
