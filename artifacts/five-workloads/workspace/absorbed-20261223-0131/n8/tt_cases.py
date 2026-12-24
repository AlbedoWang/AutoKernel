import os
from dataclasses import dataclass
from pathlib import Path

import torch
from torchtitan.components.checkpointer import CheckpointManager
from torchtitan.components.data import ConcatThenSplitPackingConfig
from torchtitan.components.data.dataset import SingleDatasetConfig, TextSequence
from torchtitan.config.parallelism import ParallelismConfig
from torchtitan.config.transform import (apply_transforms, AsyncTensorParallelTransform,
                                         ContextParallelTransform, LoRATransform)
from torchtitan.models.llama3 import build_model_config
from torchtitan.models.common.attention import VarlenInnerAttention
from torchtitan.models.common.attention.cp_attention import UlyssesVarlenInnerAttention
from torchtitan_recipes.models.llama3 import llama3_8b, llama3_70b

root = Path(__file__).resolve().parents[2]
length = 16384

@dataclass(frozen=True)
class _Windows:
    def build(self):
        ids = torch.load(root/"eight/tokens.pt", weights_only=True).numpy()
        return tuple(TextSequence(input_ids=ids[i:i+length], labels=ids[i+1:i+length+1])
                     for i in (0, length))

def _config(size, tp, asynchronous=False, lora=False):
    config = (llama3_8b if size=="8B" else llama3_70b)(seq_len=length)
    cp = 8 // tp
    config.parallelism = ParallelismConfig(tensor_parallel_degree=tp, context_parallel_degree=cp,
                                           data_parallel_shard_degree=1)
    config.model = build_model_config(size, seq_len=length, parallelism=config.parallelism)
    if size=="70B":
        config.model.layers = config.model.layers[:4]
    for layer in config.model.layers:
        layer.attention.rope.scaling = None
    config.training.num_tokens_per_microbatch_per_dp_rank = length
    config.training.num_tokens_per_train_step = length
    config.training.steps = 2 if size=="8B" else 1
    config.activation_remat = None
    config.precision.reduce_dtype = "bfloat16"
    config.dataloader.dataset = ConcatThenSplitPackingConfig(dataset=SingleDatasetConfig(source=_Windows()))
    config.dataloader.shuffle = False
    config.dataloader.max_num_documents = 1
    config.hf_assets_path = str(root/"eight")
    config.dump_folder = str(root/"tt-output"/os.environ.get("CONFIG","precheck"))
    if size=="8B":
        config.checkpointer = CheckpointManager.Config(load_only=True, initial_load_in_hf=True,
            initial_load_path=config.hf_assets_path, initial_load_model_only=True)
        opt, = config.optim.optimizer.optimizers
        opt.lr, opt.betas, opt.eps, opt.weight_decay = .001, (.9,.95), 1e-8, 0.
        config.optim.max_norm = float("inf")
        config.optim.lr_scheduler.warmup_steps = 0
        config.optim.lr_scheduler.min_lr_factor = 1.
    transforms = []
    if asynchronous:
        transforms.append(AsyncTensorParallelTransform(enable_sequence_parallel=True,
                                                       disable_inplace_wgrad_accum=True))
    if cp>1:
        transforms.append(ContextParallelTransform(inner_attention_map={
            VarlenInnerAttention: UlyssesVarlenInnerAttention}))
    if lora:
        transforms.append(LoRATransform(rank=8, alpha=16., target_modules=["wqkv","wo","w13","w2"]))
    return apply_transforms(config, transforms)

def eight_tp(): return _config("8B",8)
def eight_async(): return _config("8B",8,True)
def four_tp(): return _config("70B",8)
def four_async(): return _config("70B",8,True)
def four_cp2(): return _config("70B",4)
def four_cp8(): return _config("70B",1)
def lora_tp(): return _config("70B",8,lora=True)
def lora_cp2(): return _config("70B",4,lora=True)
def lora_cp8(): return _config("70B",1,lora=True)
