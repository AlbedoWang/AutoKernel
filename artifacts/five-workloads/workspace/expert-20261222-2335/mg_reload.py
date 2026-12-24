import hashlib
import json
from pathlib import Path
import torch
import torch.distributed as dist
from tokenizers import Tokenizer
from examples.inference.offline_inference import add_offline_inference_args
from megatron.core.inference.apis import MegatronLLM, SamplingParams
from megatron.core.process_groups_config import ProcessGroupCollection
from megatron.core.transformer.attention import resolve_absorbed_mla_decode_kernel
from megatron.inference.utils import get_inference_config_from_model_and_args, get_model_builder, inference_config_from_args
from megatron.training import initialize_megatron
from megatron.training.arguments import parse_and_validate_args
from megatron.training.global_vars import get_tokenizer, set_run_config, get_run_config

with torch.inference_mode():
    args = parse_and_validate_args(extra_args_provider=add_offline_inference_args,
        args_defaults={"no_load_rng":True,"no_load_optim":True})
set_run_config(inference_config_from_args(args))
initialize_megatron()
pg = ProcessGroupCollection.use_mpu_process_groups()
builder = get_model_builder(args, get_run_config().tokenizer, pg_collection=pg)
model, = builder.build_distributed_models(pg_collection=pg, wrap_with_ddp=False)
model.eval()
config = get_inference_config_from_model_and_args(model, args)
if not dist.get_rank():
    print("INFERENCE", config, flush=True)
    print("MODEL",model.config, flush=True)
    print("DECODE", resolve_absorbed_mla_decode_kernel(model.config))
    for name, p in model.named_parameters():
        print(name, p.shape, p.dtype, getattr(p,"tensor_model_parallel",None),flush=True)
from mg_state2 import state
state(model,True)
down=next(p for k,p in model.named_parameters() if k.endswith("linear_qkv_down_proj.weight"))
print("down projection",dist.get_rank(),down.shape,down.dtype,flush=True)
assert down.shape == ((1536+512+64)//8,7168)
shards=[]
for part in torch.split(down.detach(),[1536//8,(512+64)//8]):
    shards.append(hashlib.sha256(part.contiguous().view(torch.uint8).cpu().numpy()).hexdigest())
hashes=[None]*8
dist.all_gather_object(hashes,shards)
if not dist.get_rank():
    print("Q-A KV-A shard hashes",hashes,flush=True)
assert all(len(set(group))==8 for group in zip(*hashes))
tok = Tokenizer.from_file("eight/tokenizer.json")
ids=[]
with open("eight/data.json") as file:
    for line in file:
        ids.append(tok.token_to_id("<|begin_of_text|>"))
        ids.extend(tok.encode(json.loads(line)["text"],add_special_tokens=False).ids)
        ids.append(tok.token_to_id("<|end_of_text|>"))
        if len(ids)>=66048: break
assert torch.equal(torch.tensor(ids[:32769]),torch.load("eight/tokens.pt",weights_only=True))
batch, length, gen = (1,66048,1) if args.enable_chunked_prefill else (8,8191,2)
prompts=[ids[i*length:(i+1)*length] for i in range(batch)]
if not dist.get_rank():
    print("PROMPTS",batch,length,gen,hashlib.sha256(torch.tensor(prompts).numpy()).hexdigest(),flush=True)
import time
chunk=args.enable_chunked_prefill
prefix,query=(65536,512) if chunk else (8191,1)
n=batch*query
start,end=[torch.cuda.Event(enable_timing=True) for _ in range(2)]
rows=[]
active=False
reference=None
def cache(ctx,total):
    pages,_,table=ctx.key_value_cache(1)
    blocks=table[:batch,:(total+63)//64].long()
    assert torch.all(blocks>=0)
    return pages[blocks].reshape(batch,-1,576)[:,:total].cpu()
def begin(mod,args,kw):
    global active,clock,reference
    ctx=kw["inference_context"]
    if ctx.active_token_count!=n:
        return
    chosen=slice(ctx.paused_request_count,ctx.total_request_count)
    if ctx.request_kv_length_offsets[chosen].tolist()!=[prefix]*batch:
        return
    assert ctx.request_query_lengths[chosen].tolist()==[query]*batch
    assert ctx.padded_active_token_count==n and bool(ctx.is_decode_only())!=chunk
    assert torch.equal(ctx.gpu_view.token_to_pos_ids[:n].cpu(),torch.arange(prefix,prefix+query).repeat(batch))
    active=True
    if not dist.get_rank() and iteration in (0,142):
        old=cache(ctx,prefix)
        x=args[0][:n].cpu()
        if reference is None:
            reference=dict(before=old,X0=x)
        print("target",iteration,prefix,query,batch,"X0",torch.equal(x,reference['X0']),
              "cache",torch.equal(old,reference['before']),flush=True)
    torch.cuda.synchronize()
    dist.barrier()
    clock=time.perf_counter()
    start.record()
def finish(mod,args,kw,out):
    global active
    if not active:
        return
    end.record()
    torch.cuda.synchronize()
    rows.append([start.elapsed_time(end),1000*(time.perf_counter()-clock)])
    active=False
    if not dist.get_rank() and iteration in (0,142):
        new=cache(kw["inference_context"],prefix+query)
        y=out[0][:n].cpu()
        if iteration==0:
            reference.update(after=new,X1=y)
        print("observed",iteration,"history",torch.equal(new[:,:prefix],reference['before']),
              "finite",torch.isfinite(y).all().item(),torch.isfinite(new).all().item(),
              "X1",torch.equal(y,reference['X1']),"cache",torch.equal(new,reference['after']),flush=True)
layer=model.module.decoder.layers[0]
layer.register_forward_pre_hook(begin,with_kwargs=True)
layer.register_forward_hook(finish,with_kwargs=True)
with MegatronLLM(model=model,tokenizer=get_tokenizer(),inference_config=config,use_coordinator=False) as llm:
    for iteration in range(3+7*20):
        results=llm.generate(prompts,SamplingParams(num_tokens_to_generate=gen,top_k=1,skip_prompt_log_probs=True))
        assert len(rows)==iteration+1 and len(results)==batch
        if iteration in (0,2,22,42,62,82,102,122,142) and not dist.get_rank():
            print("iteration",iteration,"requests",[(len(r.prompt_tokens),r.generated_tokens) for r in results],flush=True)
all_rows=[None]*8
dist.all_gather_object(all_rows,rows)
if not dist.get_rank():
    print("MLA event wall",json.dumps(all_rows),flush=True)
dist.destroy_process_group()
