import torch,flash_cases
from torchtitan.config.loader import ConfigLoader,format_config
from pathlib import Path
for name in ('eight_tp','eight_async'):
    print(name,flush=True)
    conf=ConfigLoader().load(['--module','flash_cases','--config',name])
    Path('logs/flash-'+name+'.txt').write_text(format_config(conf))
    with torch.device("meta"):
        model=conf.model.build()
    print(name,len(conf.model.layers),conf.training,conf.precision,flush=True)
    print('tensor count',sum(1 for x in model.parameters() if x.requires_grad))
    for k,p in model.named_parameters():
        if k.startswith('layers.0.') or not k.startswith('layers.'):
            print(k,list(p.shape),p.dtype,p.requires_grad,flush=True)
