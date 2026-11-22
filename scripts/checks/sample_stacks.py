"""Run a script with a stack dump every N seconds (a poor man's sampling profiler where ptrace is not allowed):
python scripts/checks/sample_stacks.py SECONDS script.py args..."""
import faulthandler
import runpy
import sys

period = float(sys.argv[1])
faulthandler.dump_traceback_later(period, repeat=True, file=sys.stderr)
sys.argv = sys.argv[2:]
runpy.run_path(sys.argv[0], run_name="__main__")
