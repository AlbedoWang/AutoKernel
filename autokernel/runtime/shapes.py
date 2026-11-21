"""Compatibility imports for callers of the runtime tile-shape helpers."""
from autokernel.mesh.shapes import axis_dim, routing_meta, tile_shape  # noqa: F401


def local_shape(g, t, lay):
    return tile_shape(g, lay, t)
