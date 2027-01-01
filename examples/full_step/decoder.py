"""Search the repeated layer at the actual depth of the training step."""
import sys
from pathlib import Path

from workloads.llama_torch import LAYERS
from workloads.cases import SEARCH_MESHES
from examples.e2e import _search


if __name__ == "__main__":
    _search(Path.cwd(), "llama_layer_train", SEARCH_MESHES[sys.argv[1]], LAYERS).rename("full8.json")
