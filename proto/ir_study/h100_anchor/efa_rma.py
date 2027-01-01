"""Original entry points for archived study tools."""
from autokernel.compiler.physical.exchange import _exchange_batches, _input_permutations, _reduction_groups, layout
from autokernel.runtime.efa_rma import _bind_reductions, Exchanges
