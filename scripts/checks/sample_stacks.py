"""Sampling profiler without ptrace: a thread reads the main thread's Python frames every PERIOD seconds and writes
the aggregated function counts (inclusive) to OUT every 20 samples.
python scripts/checks/sample_stacks.py PERIOD OUT script.py args..."""
import collections
import runpy
import sys
import threading
import time

period, out = float(sys.argv[1]), sys.argv[2]
main = threading.main_thread().ident
counts, leaf = collections.Counter(), collections.Counter()
samples = [0]


def sampler():
    while True:
        time.sleep(period)
        frame = sys._current_frames().get(main)
        seen = set()
        first = True
        while frame is not None:
            key = f"{frame.f_code.co_filename.split('autokernel/')[-1]}:{frame.f_code.co_name}"
            if first:
                leaf[f"{key}:{frame.f_lineno}"] += 1
                first = False
            if key not in seen:
                counts[key] += 1
                seen.add(key)
            frame = frame.f_back
        samples[0] += 1
        if samples[0] % 20 == 0:
            with open(out, "w") as f:
                f.write(f"samples {samples[0]}\n-- inclusive\n")
                f.writelines(f"{n:6d} {k}\n" for k, n in counts.most_common(40))
                f.write("-- leaf\n")
                f.writelines(f"{n:6d} {k}\n" for k, n in leaf.most_common(20))


threading.Thread(target=sampler, daemon=True).start()
sys.argv = sys.argv[3:]
runpy.run_path(sys.argv[0], run_name="__main__")
