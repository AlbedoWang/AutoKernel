"""Directories of the code generators: the device runtime headers (rt/), the CUDA headers generated sources include
(skel/: the packed-row T1 kernel of the grouped launch and the Lamport all-gather) and the generated sources themselves
(gen/, written on demand)."""
import os

CODEGEN = os.path.dirname(os.path.abspath(__file__))
RT = os.path.join(CODEGEN, "rt")
SKEL = os.path.join(CODEGEN, "skel")
GEN = os.path.join(CODEGEN, "gen")
