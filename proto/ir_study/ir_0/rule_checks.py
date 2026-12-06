"""Unit-level evidence for the rules that exclude patterns from IR-0: each case is one Tiling of the attention or the O
projection of the traced layer (S 32768), passed to mesh/ir.check_tiling and mesh/steps.derive_steps; the exception
(the rule) or "legal" is printed, together with membership in mesh/candidates.tilings.
usage: rule_checks.py"""
import sys

from autokernel.mesh import candidates as C
from autokernel.mesh.ir import BLOCK, Illegal, Tiling, check_tiling
from autokernel.mesh.steps import derive_steps

sys.path.insert(0, __file__.rsplit("/", 1)[0])
from space_count import MESHES, config, graph  # noqa: E402

H, Q, K, G = "k_proj_weight00", "s", "s_k", "q_proj_weight001"     # kv heads, queries, keys, q heads per kv head
CASES = [
    ("flat8", "attention26", "HP x CP on one mesh dim: heads mapped, ring over keys", ((("u", H),), ((K, 1, ("u",)),))),
    ("flat8", "attention26", "head-streamed AG-KV (outside the catalog)", ((("u", Q),), ((H, 1, ("u",)),))),
    ("2x4", "attention26", "Mercury fig. 13: heads and keys joined on dim b", ((("a", H), ("b", H), ("b", K)), ())),
    ("2x4", "attention26", "Mercury fig. 13: two shifts on one op", ((("a", H), ("b", Q)), ((K, 1, ("b",)), (Q, 1, ("b",))))),
    ("2x4", "attention26", "ring over a sub-block of the mapped query axis", ((("a", Q), ("b", Q)), ((Q, 1, ("b",)),))),
    ("2x4", "einsum27", "O-proj reduction shift over the mapped heads", ((("a", Q), ("b", H)), ((H, 1, ("a",)),))),
    ("2x4", "einsum27", "O-proj reduction shift over q heads per kv head", ((("a", Q), ("b", H)), ((G, 1, ("a",)),))),
    ("2x4", "einsum27", "O-proj reduction shift over the head dim", ((("a", Q), ("b", H)), (("v_proj_weight01", 1, ("a",)),))),
    ("2x4", "attention26", "USP (U on b, ring on a)", ((("a", Q), ("b", H)), ((K, 1, ("a",)),))),
]


def main():
    graphs = {}
    for mesh, op_name, what, (mp, ser) in CASES:
        if mesh not in graphs:
            graphs[mesh] = graph(config("32768"), MESHES[mesh])[1]
        g = graphs[mesh]
        op = g.op_by_name(op_name)
        t = Tiling("mesh", op_name, tuple((u, a, BLOCK) for u, a in mp), tuple((x, c, D, BLOCK) for x, c, D in ser))
        try:
            check_tiling(g, t)
            if t.mesh_serial:
                derive_steps(g, op, t)
            verdict = "legal"
        except Illegal as e:
            verdict = f"{type(e).__name__}: {e}"
        member = t in set(C.tilings(g, op, serial=True))
        print(f"{mesh:5s} {op_name:11s} {what:58s} {t.describe():40s} in space {member!s:5s} {verdict}")


if __name__ == "__main__":
    main()
