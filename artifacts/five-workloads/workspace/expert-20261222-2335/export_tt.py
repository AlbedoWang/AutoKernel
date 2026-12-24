"""Export the first TP8 initialization from the official Trainer in HF layout."""
import json
from pathlib import Path
import torch
import torch.distributed as dist
from safetensors.torch import save_file
from torch.nn.modules.module import register_module_forward_hook
from torch.optim.optimizer import register_optimizer_step_pre_hook
from torchtitan.models.llama3.model import Llama3Model
from torchtitan.models.llama3.state_dict_adapter import Llama3StateDictAdapter
from tt_cases import four_tp as tp,root

def four_tp():
    cfg=tp()
    cfg.debug.seed=0
    folder=Path(__file__).resolve().parent
    cfg.dump_folder=str(folder/"runs"/"export")
    model=[]
    def read(mod,args,out):
        if isinstance(mod,Llama3Model):
            model.append(mod)
    @torch.no_grad()
    def export(opt,args,kwargs):
        if not isinstance(opt,torch.optim.AdamW):
            return
        owner,=model
        weights=Llama3StateDictAdapter(cfg.model,cfg.hf_assets_path).to_hf(dict(owner.named_parameters()))
        assert len(weights)==39, list(weights)
        dest=folder/"weights"
        dest.mkdir(exist_ok=True)
        total=0
        index={}
        for i,(k,tensor) in enumerate(weights.items(),1):
            full=tensor.full_tensor() if hasattr(tensor,"full_tensor") else tensor
            if not dist.get_rank():
                value=full.detach().cpu().contiguous()
                name=f"model-{i:05d}-of-{len(weights):05d}.safetensors"
                if k.startswith("model.layers."):
                    baseline=torch.load(root/"tt-source"/f"base-{k}.pt",map_location="cpu",weights_only=True,mmap=True)
                    assert torch.equal(value.bfloat16(),baseline),k
                print("export",k,value.shape,value.dtype,flush=True)
                save_file({k:value},dest/name,metadata={"format":"pt"})
                total+=value.numel()*value.element_size()
                index[k]=name
            del full
        if not dist.get_rank():
            (dest/"model.safetensors.index.json").write_text(json.dumps({"metadata":{"total_size":total},"weight_map":index}))
            print("exported",len(index),"tensors including 36 exact BF16 decoder weights",flush=True)
        dist.barrier()
    register_module_forward_hook(read)
    register_optimizer_step_pre_hook(export)
    return cfg
