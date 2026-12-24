import json,sys
from pathlib import Path
from collections import Counter
root=sys.argv[1]
for host in (0,1):
    files=list(Path(f"node{host}",root).glob("rank-*.json"))
    assert len(files)==8,(host,len(files))
    for f in sorted(files):
        pairs=json.loads(f.read_text())['byname']
        kernels=Counter()
        for kind,n,count,tm in pairs:
            if "FlashAttnFwd" in n:kernels["fwd"]+=count
            if "FlashAttnBwdSm" in n:kernels["bwd"]+=count
            if "cudnn" in n.lower() and ("sdpa" in n.lower() or "fmha" in n.lower()):kernels["cudnn"]+=count
        print(f,dict(kernels))
        assert kernels['fwd']>=32 and kernels['bwd']>=32 and not kernels['cudnn'],(f,kernels,[v[1][:128] for v in pairs if v[0]=='attention'][:8])
