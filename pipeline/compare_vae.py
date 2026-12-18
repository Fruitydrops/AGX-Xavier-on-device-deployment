"""Compare matched VAE-marker traces from pipeline/. Times in ms."""
from pathlib import Path
from statistics import median
import json,sys

def load(stamp):
    rows=list(map(json.loads,Path(f'results/{stamp}-longcatS-w500-c3.jsonl').read_text().splitlines()))
    assert len(rows)==10
    for r in rows:
        assert r['finish']=='stop' and len(r['vae_ms'])==len(r['blocks'])==len(r['segments'])
        assert all(t<=v<=b for (t,_),v,(b,_,_) in zip(r['segments'],r['vae_ms'],r['blocks']))
        r['stable']=r['ttfw']+r['debt']
        r['T3'],r['T6']=r['marks']['3'],r['marks']['6']
        r['tail2']=r['blocks'][1][0]-r['vae_ms'][1]
        r['next']=r['segments'][2][0]-r['vae_ms'][1]
    return rows
base=load(sys.argv[1])
for stamp in sys.argv[1:]:
    rows=load(stamp)
    for a,b in zip(base,rows):
        for key in ('idx','input','answer','llm_backend','audio_ms','cap_ms'):assert a[key]==b[key],key
        for key in ('segments','blocks'):assert [x[1:] for x in a[key]]==[x[1:] for x in b[key]],key
    print(stamp,rows[0]['resume'],'debt-free',sum(r['debt']==0 for r in rows))
    for k in ('tail2','next','ttfw','stable','T3','T6','done'):
        v=sorted(r[k] for r in rows)
        print(k,round(median(v),1),round(v[8],1),'paired delta',round(median(b[k]-a[k] for a,b in zip(base,rows)),1),'faster',sum(b[k]<a[k] for a,b in zip(base,rows)))
