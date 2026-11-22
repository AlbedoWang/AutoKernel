"""Search spaces restricted to the specification's own cuts (Space.rewrites off): the regression mode of
PLAN_redesign §6 ("restricted to the old values, results unchanged").  Tests that pin a saved plan, or choose
tilings by op name, build in these spaces so that the problem has exactly the specification's ops."""
import dataclasses

from autokernel.search.space import BASE, FULL

SPEC = dataclasses.replace(BASE, rewrites=False)
SPEC_FULL = dataclasses.replace(FULL, rewrites=False)
