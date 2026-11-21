"""Prices frozen with the selected execution body, in seconds of compute and link occupancy."""
from dataclasses import replace

from autokernel.mesh.ir import Illegal


def price(frag):
    try:
        return tuple(dict(frag.body.args)["price"])
    except KeyError as error:
        raise Illegal(f"{frag.key}: execution fragment has no constructed price") from error


def _priced(frag, compute, link=0.0):
    if frag is None:
        return None
    args = dict(frag.body.args)
    args["price"] = (float(compute), float(link))
    return replace(frag, body=replace(frag.body, args=tuple(args.items())))


def _cost(candidate):
    frag = candidate.frag
    if frag is not None and "price" in dict(frag.body.args):
        return price(frag)
    return candidate.time, getattr(candidate, "link", 0.0)
