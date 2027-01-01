"""Original entry points for archived study tools."""
from autokernel.compiler.physical.transfers import (
    _cross_phase, _direct_exchanges, _direct_gathers, _gather_batches, _gradient_nodes, _reuse,
)
from autokernel.compiler.physical.views import _matrix_view, _shard_runs
from autokernel.compiler.schedule.prefetch import _fill_gaps, _first_use, _frontier
from autokernel.runtime.stack import _assemble, Stack


def _boundary_transfers(out, middle):
    from autokernel.compiler.physical.exterior import _boundary_transfers as transfers
    return transfers(out.physical, middle, out.pairing)
