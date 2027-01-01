"""Original study imports. The compiler owns Block IR."""
from autokernel.compiler.ir.block import (
    LOCAL, MERGES, ROUTES, TIME, AxisSplit, BlockProgram, OpMapping, _square_rotation, blocks, check_family,
    clip, instantiate, is_spatial, radix, reads, relay_digit, spatial_values, successor, timed, values, whole_axes,
)

Digit = AxisSplit
Family = OpMapping
Program = BlockProgram
