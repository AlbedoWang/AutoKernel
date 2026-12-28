from pathlib import Path
import json
import sys
from shutil import copyfile
files=[Path('full-'+m)/'winner.json' for m in (sys.argv[1:] or ('8','2x4','4x2'))]
best=min(files,key=lambda f:json.loads(f.read_text())['s1']['makespan'])
for p in files:
    j=json.loads(p.read_text())
    print(p,j['s1']['makespan'],'selected',p==best)
    print(j['program'].keys(),j['plan'].keys())
    print(str(j['program']['families'])[:80])
    for f in j['program']['families']:
        if 'attention' in str(f):print(f)
copyfile(best,'winner.json')
