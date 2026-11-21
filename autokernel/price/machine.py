"""Machine model and measured library-leaf tables of a machine (data/machines/<m>.json, data/tables/<host>/)."""
import os

from autokernel import paths
from autokernel.price import hw
from autokernel.price.hw import Machine  # noqa: F401  (re-exported)
from autokernel.price.leaf_tables import LeafTable

_CACHE = {}


def load(name=None):
    """(Machine, LeafTable) for a machine name (default $AK_MACHINE, else h200x2), cached"""
    name = name or os.environ.get("AK_MACHINE", "h200x2")
    if name not in _CACHE:
        m = hw.Machine.load(name if os.path.isabs(name) else paths.machine_json(name))
        path = paths.table(paths.host(name), "leaf_tables")
        _CACHE[name] = (m, LeafTable(path if os.path.exists(path) else None, machine=m))
    return _CACHE[name]
