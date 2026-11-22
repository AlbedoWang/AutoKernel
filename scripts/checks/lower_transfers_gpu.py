"""tests/gpu/test_lower_transfers.main under faulthandler (torchrun --nproc_per_node=8): the segfault's stack"""
import faulthandler
import sys

faulthandler.enable(all_threads=True)
sys.argv = [sys.argv[0]]
from tests.gpu.test_lower_transfers import main  # noqa: E402
main()
