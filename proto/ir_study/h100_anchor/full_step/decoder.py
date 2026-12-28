"""Search the repeated layer at the actual depth of the training step."""
import sys
from pathlib import Path

from autokernel.workloads.llama_torch import LAYERS
from proto.ir_study.common.cases import SEARCH_MESHES
from proto.ir_study.h100_anchor.e2e import _search


if __name__ == "__main__":
    _search(Path.cwd(), "C8", SEARCH_MESHES[sys.argv[1]], LAYERS).rename("full8.json")
