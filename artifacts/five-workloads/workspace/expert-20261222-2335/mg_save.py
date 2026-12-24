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
from mg_state import state
state(model,False)
dist.destroy_process_group()
