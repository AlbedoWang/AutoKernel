"""Megatron Core paged prefill of the same layer, suffix and KV prefix as AK and AP."""
import json
import os
import sys
from pathlib import Path

import torch
import torch.distributed as dist
from megatron.core import parallel_state
from megatron.core.inference.config import InferenceConfig
from megatron.core.inference.contexts.dynamic_context import DynamicInferenceContext
from megatron.core.inference.inference_request import DynamicInferenceRequest
from megatron.core.inference.sampling_params import SamplingParams
from megatron.core.models.gpt.gpt_layer_specs import get_gpt_layer_with_transformer_engine_spec
from megatron.core.tensor_parallel.random import model_parallel_cuda_manual_seed
from megatron.core.transformer.multi_latent_attention import FusedMLASelfAttention
from megatron.core.transformer.spec_utils import build_module
from megatron.core.transformer.transformer_config import MLATransformerConfig

from autokernel.runtime.nccl_env import configure_nccl
from proto.ir_study.h100_anchor.native_baselines.gate import capture, measure, profile, rel_error
from proto.ir_study.h100_anchor.native_baselines.titan import interleave_rope_rows


def load(layer, state, cfg, rank):
    tp = cfg.tensor_model_parallel_size
    rope = cfg.qk_pos_emb_head_dim
    def shard(name, dim=0):
        w = state[name + '.weight']
        assert w.size(dim) % tp == 0
        return w.chunk(tp, dim)[rank]
    kv = interleave_rope_rows(state['self_attn.kv_a_proj_with_mqa.weight'], 1, rope)
    values = {
        'self_attention.linear_qkv_down_proj.weight': torch.cat(
            (shard('self_attn.q_a_proj'), kv.chunk(tp)[rank])),
        'self_attention.linear_qkv_down_proj.layer_norm_weight': state['input_layernorm.weight'],
        'self_attention.linear_q_up_proj.weight': interleave_rope_rows(
            shard('self_attn.q_b_proj'), cfg.num_attention_heads // tp, rope),
        'self_attention.linear_q_up_proj.layer_norm_weight': state['self_attn.q_a_layernorm.weight'],
        'self_attention.linear_kv_up_proj.weight': shard('self_attn.kv_b_proj'),
        'self_attention.linear_kv_up_proj.layer_norm_weight': state['self_attn.kv_a_layernorm.weight'],
        'self_attention.linear_proj.weight': shard('self_attn.o_proj', 1),
        'mlp.linear_fc1.weight': torch.cat((shard('mlp.gate_proj'), shard('mlp.up_proj'))),
        'mlp.linear_fc1.layer_norm_weight': state['post_attention_layernorm.weight'],
        'mlp.linear_fc2.weight': shard('mlp.down_proj', 1),
    }
    params = dict(layer.named_parameters())
    if rank == 0:
        print({k: (p.shape, p.dtype) for k,p in params.items()}, flush=True)
    assert params.keys() == values.keys(), params.keys() ^ values.keys()
    record = {}
    for name, p in params.items():
        src = values[name].bfloat16()
        assert p.shape == src.shape and p.dtype == src.dtype
        p.copy_(src)
        assert torch.equal(p.cpu(), src)
        record[name] = [list(p.shape), p.untyped_storage().nbytes()]
    assert sum(p.numel() for p in params.values() if p.ndim == 2) * tp == sum(
        p.numel() for p in state.values() if p.ndim == 2)
    return record


def setup(ex, rank, job):
    h = ex['config']
    b, seq = 1, ex['seq']
    nq=ex['x'].size(0)
    prefix=seq-nq
    cfg = MLATransformerConfig(
        num_layers=1, hidden_size=h['hidden_size'], ffn_hidden_size=h['intermediate_size'],
        num_attention_heads=h['num_attention_heads'], q_lora_rank=h['q_lora_rank'],
        kv_lora_rank=h['kv_lora_rank'], qk_head_dim=h['qk_nope_head_dim'],
        qk_pos_emb_head_dim=h['qk_rope_head_dim'], v_head_dim=h['v_head_dim'],
        softmax_scale=h['qk_head_dim']**-0.5, qk_layernorm=True, rope_type="rope", rotary_scaling_factor=1.0,
        rotary_base=h['rope_parameters']['rope_theta'], cache_mla_latents=True,
        mla_down_proj_fusion=True, normalization="RMSNorm", layernorm_epsilon=h['rms_norm_eps'],
        activation_func=torch.nn.functional.silu, gated_linear_unit=True, add_bias_linear=False,
        transformer_impl="transformer_engine", tensor_model_parallel_size=dist.get_world_size(),
        sequence_parallel=False, bf16=True, params_dtype=torch.bfloat16, hidden_dropout=0.,
        attention_dropout=0., apply_rope_fusion=False)
    spec = get_gpt_layer_with_transformer_engine_spec(qk_layernorm=True, multi_latent_attention=True,
                                                      mla_down_proj_fusion=True)
    layer = build_module(spec, config=cfg, layer_number=1).cuda().eval()
    a = layer.self_attention
    info = load(layer, ex['hf'], cfg, rank)
    ic = InferenceConfig(max_sequence_length=seq, buffer_size_gb=(seq+512)*576*2/1024**3, enable_chunked_prefill=True, materialize_only_last_token_logits=False,
                         num_speculative_tokens=0, block_size_tokens=64, max_requests=dist.get_world_size(),
                         max_tokens=b*seq, num_cuda_graphs=0, unified_memory_level=0)
    if rank == 0:
        (job / 'config.txt').write_text(f'{cfg}\n{ic}\n{layer}\n')
    ctx = DynamicInferenceContext(model_config=cfg, inference_config=ic)
    req=DynamicInferenceRequest(request_id=0,prompt_tokens=torch.arange(seq),
                                 sampling_params=SamplingParams(num_tokens_to_generate=1))
    ctx.add_request(req,prefill_chunk_length=prefix)
    ctx.chunked_prefill_request_id=req.request_id
    req.remaining_prompt_tokens=req.remaining_prompt_tokens[prefix:]
    req.finished_chunk_token_count+=prefix
    ctx.initialize_attention_state()
    ctx.update_requests(active_requests_mask=torch.ones(1, dtype=torch.int32, device='cuda'),
                        new_tokens=torch.full((1,),prefix,dtype=torch.long,device='cuda'))
    ctx.chunked_prefill_request_id=-1
    ctx.add_request(req)
    ctx.initialize_attention_state()
    cache, _, table = ctx.key_value_cache(1)
    ids=table[:b,:seq//ic.block_size_tokens].long()
    lengths=ctx.cu_kv_lengths()[1].tolist()
    if rank==0:
        print("layer context",a._resolve_flash_version(),a.softmax_scale,cache.shape,ids[:,[0,-1]],lengths,ctx.cu_query_lengths(),ctx.active_token_count,ctx.padded_active_token_count,flush=True)
    assert ctx.active_token_count==ctx.padded_active_token_count==nq and lengths == [seq]+[0]*(len(lengths)-1)
    assert not ctx.is_decode_only() and not a._absorbs_cached_latents(ctx)
    assert a._resolve_flash_version()==(False,True)
    assert a.softmax_scale == (cfg.qk_head_dim + cfg.qk_pos_emb_head_dim)**-0.5
    return layer, ctx, cache, ids, info


def main():
    local_rank = int(os.environ['LOCAL_RANK'])
    torch.cuda.set_device(local_rank)
    torch.set_grad_enabled(False)
    configure_nccl()
    dist.init_process_group('nccl', device_id=torch.device('cuda', local_rank))
    parallel_state.initialize_model_parallel(tensor_model_parallel_size=dist.get_world_size())
    rank = parallel_state.get_tensor_model_parallel_rank()
    model_parallel_cuda_manual_seed(123)
    job, arm = Path(sys.argv[1]), sys.argv[2]
    assert arm=='native'
    ex = torch.load('rotary.pt', map_location='cpu', mmap=True, weights_only=True)
    layer, ctx, cache, ids, weights = setup(ex, rank, job)
    x = ex['x'].bfloat16().cuda().unsqueeze(1)
    inputs = torch.load('cache.pt', weights_only=True, mmap=True)
    old = torch.cat([inputs[t] for t in ('Kcbefore_0', 'Vcbefore_0')], dim=-1).cuda()
    nq=x.size(0)
    assert cache.dtype == old.dtype
    pages = old.view(*ids.shape, *cache.shape[1:])

    def fwd():
        return layer(x, attention_mask=None, inference_context=ctx)[0]

    def check(y):
        got = cache[ids].reshape_as(old)
        kc, vc = got.split([ex['refs'][t].shape[-1] for t in ('Kc_0','Vc_0')], -1)
        metrics = {}
        for t, v in [('X1', y[:,0]), ('Kc_0', kc), ('Vc_0', vc)]:
            ref = ex['refs'][t]
            assert v.shape == ref.shape
            v = v.cpu()
            metrics[t] = rel_error(v, ref)
            xx, yy = v[-nq:].float(), ref[-nq:].float()
            metrics[t+'_worst_position'] = float(((xx-yy).norm(dim=1)/(yy.norm(dim=1)+1e-30)).max())
            if t != 'X1':
                metrics[t+'_last'] = rel_error(v[-nq:], ref[-nq:])
        prefix = torch.equal(got[:-nq], old[:-nq])
        if rank == 0:
            print('errors', metrics, 'prefix', prefix, flush=True)
        assert prefix and all(v <= 0.025 for v in metrics.values())
        return metrics

    cache[ids] = pages
    eager = check(fwd())
    for _ in range(3):
        fwd()
    holder = {}
    graph = capture(lambda: holder.update(y=fwd()))
    cache[ids] = pages
    graph.replay()
    graph_err = check(holder['y'])
    audit = [None]*dist.get_world_size()
    dist.all_gather_object(audit, dict(rank=rank, weights=weights, eager=eager, graph=graph_err,
                                     pages=ids[:, [0,-1]].tolist(), prefix=True))
    if rank == 0:
        (job / 'audit.json').write_text(json.dumps(audit, indent=2))
    if '--profile' in sys.argv:
        profile(graph)
    else:
        result = measure(graph, fwd)
        result.update(arm=arm, rel_err_graph=max(graph_err.values()), rel_err_eager=max(eager.values()))
        check(holder['y'])
        if rank == 0:
            (job / 'results.jsonl').write_text(json.dumps(result)+'\n')
    dist.barrier()
    del graph
    torch.cuda.synchronize()
    dist.barrier()
    parallel_state.destroy_model_parallel()
    dist.destroy_process_group()


if __name__ == '__main__':
    main()
