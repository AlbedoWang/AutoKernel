import re
from pathlib import Path
for name in ("tp","async"):
    for host in range(2):
        directory=Path(f'node{host}')
        log=(directory/f'input-{name}.log').read_text()
        assert (directory/f'input-{name}.exit').read_text().strip()=='0'
        values=re.findall(r'CP value (\d+) (\d+) (inputs|labels) Tensor \(8192,\) (\d+) (\d+) True',log)
        blocks=re.findall(r'block inputs (\d+) (\d+) 32 \{\(1024, 4096\)\}',log)
        coords=[(str(r),str(i)) for r in range(host*8,(host+1)*8) for i in (1,2)]
        expected=[]
        for r,i in coords:
            j=(int(i)-1)*16384+host*8192
            expected.extend((r,i,key,str(j),str(j+8192)) for key in ('inputs','labels'))
        assert sorted(blocks)==sorted(coords),(name,host,len(blocks))
        assert sorted(values)==sorted(expected),(name,host,len(values))
        print(name,host,'pairs of input and label slices',len(values)//2,'hidden shapes',32*len(blocks),'PASS')
