import sys,statistics as st,json,math,re
from pathlib import Path
sys.path.insert(0,'../../pipeline')
from windows import measure
def read(stamp,cut):
    return list(map(json.loads,Path(f'../../pipeline/results/{stamp}-longcatS-w500-c{cut}.jsonl').read_text().splitlines()))
def stats(v):return f'{st.median(v):.0f}/{sorted(v)[math.ceil(.9*len(v))-1]:.0f}' if v else '-'
for cut in [3,0]:
    base=read('20261217-220155',cut)
    for stamp in ['20261217-220155']+sys.argv[1:]:
        a=read(stamp,cut);assert len(a)==10
        for r,b in zip(a,base):
            assert r['idx']==b['idx'] and r['input']==b['input'] and r['finish']=='stop'
            assert re.sub(r'\s','',''.join(x[1] for x in r['segments']))==re.sub(r'\s','',r['answer'])
            assert len(r['segments'])==len(r['blocks'])
            m=measure(r['blocks'],r['done']);assert m['debt']==r['debt'] and m['windows']==r['windows']
            r.update(stable=r['debt']+r['ttfw'],**{'T'+k:v for k,v in r['marks'].items()})
        print(stamp,cut,'same',sum(x['answer']==y['answer'] for x,y in zip(a,base)),'stable<=2',sum(x['stable']<=2000 for x in a),'debt-free',sum(x['debt']==0 for x in a),'packets',sum(len(x['blocks']) for x in a))
        print(' '.join(k+':'+stats([r[k] for r in a if k in r]) for k in ['ttfw','T3','T6','T9','done','stable','debt','audio_ms']))
