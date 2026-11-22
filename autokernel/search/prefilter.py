"""Registered prefilters (PLAN_redesign §3.3, invariant I2).

Legality is decided by the constructors (mesh/frag.py: op_frag, edge_program, serial_frag, xfer_frag): a point is
legal iff its constructor returns a Frag. Enumeration may skip points cheaply before constructing them, but only
through a predicate registered here, against the constructor it stands in for. A registered prefilter must only save
work: tests/unit/test_prefilters.py builds problems with every prefilter switched to "accept" and requires the same
constructed candidates (a point a prefilter rejects is rejected by its constructor too).
"""
from __future__ import annotations

from contextlib import contextmanager
from functools import wraps

REGISTRY = {}           # qualified name -> (constructor name, accept value)
_ENABLED = [True]


def prefilter(of, accept):
    """Register `fn` as a prefilter of constructor `of`; `accept` is the value meaning "do not skip"."""
    def wrap(fn):
        name = f"{fn.__module__}.{fn.__qualname__}"
        REGISTRY[name] = (of, accept)

        @wraps(fn)
        def call(*args, **kwargs):
            if not _ENABLED[0]:
                return accept
            return fn(*args, **kwargs)
        call.prefilter_of = of
        return call
    return wrap


@contextmanager
def disabled():
    """Every registered prefilter accepts (the constructors alone decide)."""
    _ENABLED[0] = False
    try:
        yield
    finally:
        _ENABLED[0] = True
