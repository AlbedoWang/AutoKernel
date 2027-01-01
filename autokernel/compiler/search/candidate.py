"""The common boundary between candidate generation, scheduling and selection."""
from typing import NamedTuple

from autokernel.compiler.cost import ScheduledGraph
from autokernel.compiler.ir.block import BlockProgram


class ScheduledProgram(NamedTuple):
    """Score is local to the current pass. Only its final scores are comparable across partitions."""

    score: float
    program: BlockProgram
    run: ScheduledGraph
