"""Use the native initial-state reader in a separate unmeasured process."""
from collections import Counter
import inspect
import sys

import torch
import torch.distributed as dist
from torchtitan.training_engine import TrainingEngine
from torchtitan.models.llama3.state_dict_adapter import Llama3StateDictAdapter
import flash_cases

def observe(conf, lora=False):
    def enter(code, offset):
        engine=inspect.currentframe().f_back.f_locals["self"]
        if engine.num_completed_steps:
            return
        model,=engine.model_parts
        expected={}
        if dist.get_rank()==0:
            root=flash_cases.root/"eight"
            hf=torch.load(root/"weights.pt",map_location="cpu",mmap=True,weights_only=True)
            expected=Llama3StateDictAdapter(conf.model,conf.hf_assets_path).from_hf(hf)
            if lora:
                expected.update(torch.load(root/"adapters.pt",map_location="cpu",weights_only=True))
        holdings=Counter()
        bad=[]
        for key,w in model.named_parameters():
            adapter='.lora_' in key
            local=w.to_local() if hasattr(w,'to_local') else w
            size=w.numel()//local.numel()
            kind='adapter' if adapter else ('matrix' if w.ndim>=2 else 'vector')
            holdings[kind,size]+=1
            if w.requires_grad!=(adapter if lora else True) or (kind=='matrix' and size*local.numel()!=w.numel()):
                bad.append(key)
            full=w.full_tensor() if hasattr(w,'full_tensor') else w
            if dist.get_rank()==0:
                target=expected.pop(key,None)
                identical=target is not None and torch.equal(full.detach().cpu(),target)
                print('loaded tensor',key,tuple(w.shape),tuple(local.shape),str(w.dtype),
                      getattr(w,'placements',None),'exact',identical,flush=True)
                if not identical:
                    bad.append(key)
            del full
        checks=[None]*dist.get_world_size()
        dist.all_gather_object(checks,(dict(holdings),bad+list(expected)))
        if dist.get_rank()==0:
            print('loaded checks',checks,flush=True)
        assert all(not mismatches and h==holdings for h,mismatches in checks)
        assert all(n==dist.get_world_size() for kind,n in holdings if kind=='matrix'),holdings
        if dist.get_rank()==0:
            print('PASS loaded weights',holdings,flush=True)
    mon=sys.monitoring
    tool=mon.PROFILER_ID
    code=inspect.unwrap(TrainingEngine.forward_backward).__code__
    mon.use_tool_id(tool,'initial tensors')
    mon.register_callback(tool,mon.events.PY_START,enter)
    mon.set_local_events(tool,code,mon.events.PY_START)
    return conf

def eight_tp(): return observe(flash_cases.eight_tp())
def eight_async(): return observe(flash_cases.eight_async())
def eight_lora(): return observe(flash_cases.eight_lora(),True)
