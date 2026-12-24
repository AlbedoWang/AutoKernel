import torch
from proto.ir_study.h100_anchor.native_baselines.export import CASES, CONFIGS, BATCH, WORLD, workload, harness, hf_module, hf_state
ex = torch.load("rotary.pt", weights_only=True, mmap=True)
model, _ = CASES["C7"]
config = dict(CONFIGS[model]["full"], max_position_embeddings=ex["seq"])
g, _ = workload(dict(kind="torch", model=model, L=1, batch=BATCH[model], mesh=[WORLD], ends={}, config=config))
values = harness.seeded_values(g, seed=0)
with torch.device("meta"):
    cfg, hf = hf_module(model, config)
state = hf_state(hf.layers[0], set(g.params) - set(g.meta["torch"]["consts"]), values)
assert state.keys() == ex["hf"].keys() and all(torch.equal(x, ex["hf"][k]) for k, x in state.items())
assert torch.equal(values["X0"], ex["x"])
cache = {t:values[t].bfloat16().contiguous() for t in ("Kcbefore_0", "Vcbefore_0")}
prefix = ex["seq"] - ex["x"].numel()//(BATCH[model]*cfg.hidden_size)
for v, t in zip(cache.values(), ["Kc_0", "Vc_0"], strict=True):
    assert torch.equal(v[..., :prefix,:], ex["refs"][t][..., :prefix,:].bfloat16())
print("identical weights, input, KV prefix",ex["x"].shape,prefix,[x.shape for x in cache.values()],flush=True)
torch.save(cache,"cache.pt")
