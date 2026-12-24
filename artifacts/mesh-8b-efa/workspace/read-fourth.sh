set -eu
cd "$(dirname "$0")"
bash fetch.sh
mkdir -p node0/eight/full4
rsync -az -e "ssh" --include='ak-*.json' --exclude='*' ak-efa0:ak-8b-run/eight/full4/ node0/eight/full4/
python3 summary-refs.py full4 >checks-full4.log
python3 - <<'PY'
import re
from pathlib import Path
from collections import Counter
for host in (0,1):
    source=Path(f"node{host}/fourthverify.log").read_text()
    observed=Counter(re.findall(r'CP inputs (\d+) (\d+) (\d+) (\d+)',source))
    correct={}
    for rank in range(host*8,host*8+8):
        for i in range(2):
            offset=i*16384+host*8192
            correct[str(rank),str(i+1),str(offset),str(offset+8192)]=2
    assert observed==correct,(host,observed)
    print('PASS AK CP',host,len(observed),'rank-step pairs checked in eager + replay')
PY
