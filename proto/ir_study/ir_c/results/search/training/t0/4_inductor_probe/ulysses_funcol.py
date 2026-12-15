"""T0.4 glue: Ulysses context parallelism around TorchTitan's varlen inner attention with pure functional collectives.

TorchTitan main's own Ulysses (models/common/attention/cp_attention.py UlyssesInnerAttention, which the Kimi K3
GraphTrainer commit 9b8c733 enables) is model-generic, but moves tokens <-> heads with spmd_types.redistribute, whose
all-to-all is eager c10d torch.distributed.all_to_all over chunk lists (spmd_types/_collectives.py _AllToAllShard).
The probe's I arms require torch.ops._c10d_functional.all_to_all_single instead, so this subclass keeps everything of
UlyssesVarlenInnerAttention (the KV-head copy when there are fewer KV heads than CP ranks, the global metadata, the
varlen FA3 call through VarlenInnerAttention.forward) and replaces only the two exchanges with
torch.distributed._functional_collectives.all_to_all_single_autograd (one _c10d_functional.all_to_all_single +
wait_tensor each way, differentiable).  It is plugged in by TorchTitan's own ContextParallelTransform
({VarlenInnerAttention: FuncolUlyssesVarlenInnerAttention}); no model code changes."""
from dataclasses import dataclass

import torch
import torch.distributed._functional_collectives as funcol

from torchtitan.distributed.parallelism_context import MeshAxisName
from torchtitan.distributed.spmd_types import spmd_mesh_group
from torchtitan.models.common.attention import VarlenInnerAttention
from torchtitan.models.common.attention.cp_attention import UlyssesVarlenInnerAttention


def tokens_to_heads(x, group):
    """[T/w, H, D] (this rank's tokens, every head) -> [T, H/w, D] (every token, this rank's head block)"""
    w = group.size()
    t, h, d = x.shape
    send = x.view(t, w, h // w, d).permute(1, 0, 2, 3).contiguous().view(w * t, h // w, d)
    recv = funcol.all_to_all_single_autograd(send, None, None, group)
    return recv.view(w * t, h // w, d)


def heads_to_tokens(x, group):
    """[T, H/w, D] -> [T/w, H, D], the inverse of tokens_to_heads"""
    w = group.size()
    t, hw, d = x.shape
    recv = funcol.all_to_all_single_autograd(x.contiguous(), None, None, group)
    return recv.view(w, t // w, hw, d).permute(1, 0, 2, 3).reshape(t // w, w * hw, d)


class FuncolUlyssesVarlenInnerAttention(UlyssesVarlenInnerAttention):
    """UlyssesVarlenInnerAttention with the exchanges as functional all_to_all_single."""

    @dataclass(kw_only=True, slots=True)
    class Config(UlyssesVarlenInnerAttention.Config):
        pass

    def forward(self, q_THK, k_THK, v_THV, **kwargs):
        cp_group = spmd_mesh_group(MeshAxisName.CP)
        if cp_group is None:
            raise RuntimeError("CP attention requires an active multi-rank CP mesh axis.")
        num_kv_heads = k_THK.shape[1]
        if num_kv_heads < cp_group.size():          # as UlyssesInnerAttention.forward: copy each KV head
            num_copies = cp_group.size() // num_kv_heads
            k_THK = k_THK.repeat_interleave(num_copies, dim=1)
            v_THV = v_THV.repeat_interleave(num_copies, dim=1)
        q_THK, k_THK, v_THV = (tokens_to_heads(x, cp_group) for x in (q_THK, k_THK, v_THV))
        out_THV = VarlenInnerAttention.forward(self, q_THK, k_THK, v_THV, **kwargs)
        return heads_to_tokens(out_THV, cp_group)
