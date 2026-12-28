import json
from pathlib import Path
import torch
from safetensors.torch import save_file
from transformers import LlamaConfig
folder=Path('.')
weights=torch.load(folder/'weights.pt',weights_only=True,mmap=True)
LlamaConfig(**torch.load(folder/'rotary.pt',weights_only=True)['config']).save_pretrained(folder)
save_file(weights,folder/'model-00001-of-00001.safetensors',metadata={"format":"pt"})
index={"metadata":{"total_size":sum(t.numel()*t.element_size() for t in weights.values())},
       "weight_map":{k:"model-00001-of-00001.safetensors" for k in weights}}
(folder/'model.safetensors.index.json').write_text(json.dumps(index))
from safetensors import safe_open
with safe_open(folder/'model-00001-of-00001.safetensors',framework="pt") as f:
    assert set(f.keys())==set(weights)
    for k,v in weights.items():
        assert torch.equal(f.get_tensor(k),v),k
print("equal HF tensors",len(weights),index['metadata'])
