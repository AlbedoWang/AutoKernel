"""T0.4: the maximum number of layers' full (data-parallel-gathered) weights alive at once, from one step's CUDA
caching-allocator history (probe.py --action memsnap; torch.cuda.memory snapshot with python + C++ stacks).
Method: an allocation is a gathered weight when its allocation stack has an all-gather frame (a frame whose function or
file name contains "all_gather" -- SimpleFSDP's / I4a's functional all_gather_into_tensor, FSDP2's foreach_all_gather
output and its per-parameter copy-out) and its size (rounded up to the allocator's 512 B) is that of one unsharded
parameter of the arm or of one whole layer (FSDP2's flat all-gather output) -- TP / SP activation all-gathers have
other sizes and are left out; it is alive from its "alloc" to its "free_completed".  Over the step's events: the alive gathered bytes, divided by one layer's unsharded parameter
bytes (probe.py's unsharded_param_bytes, summed per layer) = layers' worth of full weights alive; and the count of
alive gathered blocks whose size equals the largest single unsharded parameter (one per layer: feed_forward.w13) when
the gathers are per parameter.  Reports the maxima and when (microseconds into the recorded step) they occur.
usage: python3 weights_alive.py SNAPSHOT.pickle ROW.json   (ROW: the memsnap row of probe_results.jsonl)"""
import json
import pickle
import sys


def main(snap, row_path):
    row = json.load(open(row_path))
    sizes = row["unsharded_param_bytes"]
    per_layer = {}
    for n, b in sizes.items():
        k = n.split(".")[1]
        per_layer[k] = per_layer.get(k, 0) + b
    layer_bytes = max(per_layer.values())
    biggest = max(sizes.values())
    rnd = lambda b: (b + 511) // 512 * 512                       # noqa: E731
    weight_sizes = {rnd(b) for b in sizes.values() if b > 0} | {rnd(b) for b in per_layer.values()}
    s = pickle.load(open(snap, "rb"))
    dev = next(i for i, t in enumerate(s["device_traces"]) if t)
    alive, cur, cur_big, best, best_big, t_best, t_big, n_ag, at_best = {}, 0, 0, 0, 0, None, None, 0, []
    for e in s["device_traces"][dev]:
        act, addr, size = e["action"], e["addr"], e["size"]
        ag = [f.get("name", "") for f in e.get("frames", [])
              if "all_gather" in (f.get("name", "") + f.get("filename", ""))] if act == "alloc" else []
        if act == "alloc" and rnd(size) in weight_sizes and ag:
            alive[addr] = (size, ag[0])
            n_ag += 1
            cur += size
            cur_big += size == biggest
            if cur > best:
                best, t_best = cur, e.get("time_us")
                at_best = sorted(alive.values(), reverse=True)
            if cur_big > best_big:
                best_big, t_big = cur_big, e.get("time_us")
        elif act == "free_completed" and addr in alive:
            size = alive.pop(addr)[0]
            cur -= size
            cur_big -= size == biggest
    out = dict(device=dev, gathered_allocations=n_ag, layer_unsharded_bytes=layer_bytes,
               max_alive_gathered_bytes=best, max_layers_equivalent=best / layer_bytes, at_us=t_best,
               max_alive_blocks_of_largest_param=best_big, largest_param_bytes=biggest, at_us_largest=t_big,
               alive_at_max=[dict(bytes=b, first_all_gather_frame=f) for b, f in at_best])
    print(json.dumps(out))
    return out


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
