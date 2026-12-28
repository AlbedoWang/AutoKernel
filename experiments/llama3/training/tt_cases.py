import os
from dataclasses import dataclass
from pathlib import Path
from autokernel.workloads.llama_torch import LAYERS

import torch
from torchtitan.components.checkpointer import CheckpointManager
from torchtitan.components.data import ConcatThenSplitPackingConfig
from torchtitan.components.data.dataset import SingleDatasetConfig, TextSequence
from torchtitan.config.parallelism import ParallelismConfig
from torchtitan.config.transform import (apply_transforms, AsyncTensorParallelTransform,
                                         ContextParallelTransform)
from torchtitan.models.llama3 import build_model_config
from torchtitan.models.common.attention import VarlenInnerAttention
from torchtitan.models.common.attention.cp_attention import UlyssesVarlenInnerAttention
from torchtitan_recipes.models.llama3 import llama3_8b

root = Path(__file__).resolve().parent
length = 16384

@dataclass(frozen=True)
class _Windows:
    def build(self):
        ids = torch.load(root/"tokens.pt", weights_only=True).numpy()
        return tuple(TextSequence(input_ids=ids[i:i+length], labels=ids[i+1:i+length+1])
                     for i in (0, length))

def _config(asynchronous=False):
    size = {16: "1B", 28: "3B", 32: "8B"}[LAYERS]
    config = llama3_8b(seq_len=length)
    tp = int(os.environ["LOCAL_WORLD_SIZE"])
    cp = int(os.environ["WORLD_SIZE"]) // tp
    config.parallelism = ParallelismConfig(tensor_parallel_degree=tp, context_parallel_degree=cp,
                                           data_parallel_shard_degree=1)
    if cp > 1:
        config.parallelism.storage_sharding.reshard_after_forward = "never"
    config.model = build_model_config(size, seq_len=length, parallelism=config.parallelism)
    if size == "8B":
        for layer in config.model.layers:
            layer.attention.rope.scaling = None
    config.training.num_tokens_per_microbatch_per_dp_rank = length
    config.training.num_tokens_per_train_step = length
    config.training.steps = 2
    config.debug.seed=0
    config.metrics.log_freq=1
    config.activation_remat = None
    config.precision.reduce_dtype = "bfloat16"
    config.dataloader.dataset = ConcatThenSplitPackingConfig(dataset=SingleDatasetConfig(source=_Windows()))
    config.dataloader.shuffle = False
    config.dataloader.max_num_documents = 1
    config.hf_assets_path = str(root)
    config.dump_folder = str(root/"tt-output"/os.environ.get("CONFIG","precheck"))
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
    configured = apply_transforms(config, transforms)
    if cp > 1:
        for layer in configured.model.layers:
            layer.attention.inner_attention.sdpa_backends = ["FLASH_ATTENTION"]
    return configured


def eight_tp():
    return _config()


def eight_async():
    return _config(True)
