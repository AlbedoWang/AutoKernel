"""Read four native TorchTitan blocks and their incoming gradients outside any timing."""
import torch
import torch.distributed as dist
from torch.nn.modules.module import register_module_forward_hook
from torch.optim.optimizer import register_optimizer_step_pre_hook
from torchtitan.models.llama3.model import Llama3Model,Llama3TransformerBlock
from torchtitan.models.llama3.state_dict_adapter import Llama3StateDictAdapter
from tt_cases import four_tp as tp,root

def four_tp():
    config=tp()
    config.debug.seed=0
    config.optim.max_norm=float("inf")
    store=root/"tt-raw"
    store.mkdir(exist_ok=True)
    model=[]
    seen=[]
    def write(k,v):
        local=v.to_local() if hasattr(v,"to_local") else v
        print('TT boundary',dist.get_rank(),k,local.shape,local.dtype,getattr(v,"placements",None),flush=True)
        torch.save(local.detach().contiguous().cpu(),store/f"{k}-{dist.get_rank()}.pt")
    def read(mod,args,out):
        if isinstance(mod,Llama3TransformerBlock):
            i=len(seen)
            seen.append(mod)
            if i==0:
                write("X0",args[0])
                args[0].register_hook(lambda x:write("dX0",x))
            write(f"X{i+1}",out)
            out.register_hook(lambda x:write(f"dX{i+1}",x))
        if isinstance(mod,Llama3Model):
            model.append(mod)
    @torch.no_grad()
    def weights(opt,args,kwargs):
        if not isinstance(opt,torch.optim.AdamW):
            return
        owner,=model
        assert len(seen)==4
        adapter=Llama3StateDictAdapter(config.model,config.hf_assets_path)
        tensors={k:v for k,v in owner.named_parameters() if k.startswith("layers.")}
        for kind,items in (("base",tensors),("grad",{k:v.grad for k,v in tensors.items()})):
            mapped=adapter.to_hf(items)
            assert len(mapped)==36,tuple(mapped)
            for k,v in mapped.items():
                if dist.get_rank()==0:
                    print("TT exported",kind,k,v.shape,v.dtype,getattr(v,"placements",None),flush=True)
                full=v.full_tensor() if hasattr(v,"full_tensor") else v
                if dist.get_rank()==0:
                    torch.save(full.bfloat16().cpu(),store/f"{kind}-{k}.pt")
    register_module_forward_hook(read)
    register_optimizer_step_pre_hook(weights)
    return config
