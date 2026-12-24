"""Persist or load a full native Megatron checkpoint before the first request."""
from pathlib import Path
import hashlib
import torch
import torch.distributed as dist
from megatron.core import dist_checkpointing

def state(model,fused):
    dest=Path(__file__).resolve().parent/"mcore-state"
    shards=model.module.sharded_state_dict()
    if fused:
        params=dist_checkpointing.load(shards,str(dest))
        result=model.module.load_state_dict(params,strict=False)
        print("load",dist.get_rank(),result,flush=True)
        # Megatron's Transformer Engine compatibility rule. Require every real tensor.
        mismatched=result.missing_keys+result.unexpected_keys
        if any(not key.endswith("._extra_state") for key in mismatched):
            raise RuntimeError(result)
    else:
        dest.mkdir(exist_ok=True)
        dist_checkpointing.save(shards,str(dest))
    hashes={}
    for name,p in model.named_parameters():
        if "down_proj.weight" not in name:
            parts=[(name,p)]
        elif fused:
            parts=zip(("Q-A","KV-A"),p.split((768,288)))
        else:
            parts=[("Q-A" if "linear_q_down" in name else "KV-A",p.chunk(2)[dist.get_rank()])]
        for key,t in parts:
            hashes[key]=hashlib.sha256(t.detach().contiguous().view(torch.uint8).cpu().numpy()).hexdigest()
    all_hashes=[None]*2
    dist.all_gather_object(all_hashes,hashes)
    if not dist.get_rank():
        import json
        print("model hashes",json.dumps(all_hashes),flush=True)
