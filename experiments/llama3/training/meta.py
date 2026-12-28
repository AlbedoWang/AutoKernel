import json, os, sys
import time
from pathlib import Path
import torch
import torch.distributed as dist
from torch.distributed.tensor import Replicate
from torch.distributed.tensor._utils import compute_local_shape_and_global_offset
from torch.distributed.fsdp import MixedPrecisionPolicy
from transformers import LlamaConfig, LlamaForCausalLM
from autoparallel.api import AutoParallel
from autoparallel.compile import autoparallel_backend
from autokernel.workloads.llama_torch import _Prefill
from proto.ir_study.h100_anchor.training import _log

class Step(_Prefill):
    def forward(self,tokens,labels):
        # One uninterrupted sequence. HF SDPA uses is_causal=True for a null padding mask.
        lm=self.causal_lm
        model=lm.model
        h=model.embed_tokens(tokens.unsqueeze(0))
        pos=torch.arange(tokens.numel(),device=tokens.device)[None]
        rope=model.rotary_emb(h,position_ids=pos)
        for layer in model.layers:
            h=layer(h,attention_mask=None,position_embeddings=rope,position_ids=pos,use_cache=False)
        logits=lm.lm_head(model.norm(h))
        return torch.nn.functional.cross_entropy(logits.squeeze(0).float(),labels)

def build(weights,rot,tok,labels):
    local = int(os.environ["LOCAL_WORLD_SIZE"])
    hosts = dist.get_world_size() // local
    dims = (hosts, local) if hosts > 1 else (local,)
    names = ("host", "local") if hosts > 1 else ("u",)
    mesh = torch.distributed.device_mesh.init_device_mesh("cuda", dims, mesh_dim_names=names)
    cfg=LlamaConfig(**rot['config'])
    cfg._attn_implementation='sdpa'
    with torch.device('meta'):
        model=Step(LlamaForCausalLM(cfg).bfloat16()).train()
    def inputs():
        return tuple(torch.empty(t.shape,dtype=t.dtype,device='cuda') for t in (tok,labels))
    pol=MixedPrecisionPolicy(param_dtype=torch.bfloat16,reduce_dtype=torch.bfloat16,output_dtype=torch.float32)
    start=time.time()
    with torch.enable_grad(),torch.nn.attention.sdpa_kernel(torch.nn.attention.SDPBackend.FLASH_ATTENTION), AutoParallel(
        model,inputs,mesh,pol,repeated_subgraphs=True,solver_time_limit_seconds=120) as ap:
        _log('AP trace',time.time()-start)
        total=sum(p.numel()*p.element_size() for p in model.parameters())
        small=sum(p.numel()*p.element_size() for p in model.parameters() if p.ndim<2)
        budget=((total-small)/mesh.size()+small)/total
        _log("parameter budget",budget,"matrix bytes",total-small,"vector bytes",small)
        if not dist.get_rank():
            Path("ap-trace.txt").write_text(ap.gm.code)
        ap.add_parameter_memory_constraint(low=None,high=budget)
        ap.add_input_constraints([(Replicate(),) * len(dims),(Replicate(),) * len(dims)])
        ap.add_output_constraints([(Replicate(),) * len(dims)])
        frozen=Path("placement.json")
        payload=[None]
        # Solve before warmup. The independent verification replays this exact placement.
        solve=sys.argv[2]=="time"
        if not dist.get_rank():
            if solve:
                if frozen.exists():
                    raise FileExistsError(frozen)
                placement=ap.optimize_placement(verbose=True)
                ap.sharding_optimizer.save_placements(str(frozen))
                Path("ap-solve.json").write_text(json.dumps(ap.sharding_optimizer.get_json(),default=str))
            payload[0]=frozen.read_text()
        with torch._subclasses.fake_tensor.unset_fake_temporarily():
            dist.broadcast_object_list(payload,src=0)
        if dist.get_rank() or not solve:
            saved=Path(f"placement-{dist.get_rank()}.json")
            saved.write_text(payload[0])
            placement=ap.sharding_optimizer.load_placements(str(saved))
        _log("AP placement",time.time()-start)
        pm=ap.apply_placement(placement)
        if not dist.get_rank():
            Path('ap-graph.txt').write_text(ap.parallel_gm.code)
    _log('AP applied',time.time()-start)
    pm.to_empty(device='cuda')
    from transformers.models.llama.modeling_llama import LlamaRotaryEmbedding
    buffers=dict(LlamaRotaryEmbedding(cfg).bfloat16().named_buffers())
    loaded=set()
    for key,p in list(pm.named_parameters())+list(pm.named_buffers()):
        name=key.removeprefix('causal_lm.')
        if name in weights:
            full=weights[name]
            loaded.add(name)
        else:
            full=buffers[name.split('.')[-1]]
        v=p.to_local() if hasattr(p,'to_local') else p
        if hasattr(p,'placements'):
            shape,off=compute_local_shape_and_global_offset(p.shape,p.device_mesh,p.placements)
            full=full[tuple(slice(o,o+n) for o,n in zip(off,shape))]
        if v.shape!=full.shape or v.dtype!=full.dtype:
            raise ValueError((name,v.shape,full.shape,v.dtype,full.dtype))
        v.copy_(full)
        assert torch.equal(v,full.cuda())
    assert loaded==weights.keys()
    compiled=torch.compile(pm,backend=autoparallel_backend(enable_ac=False))
    from measure import loss_end
    def step():
        pm.zero_grad(set_to_none=True)
        with torch.enable_grad(),torch.nn.attention.sdpa_kernel(torch.nn.attention.SDPBackend.FLASH_ATTENTION):
            loss=compiled(tok,labels)
            loss_end.record()
            loss.backward()
        return loss.detach()
    return pm,step
