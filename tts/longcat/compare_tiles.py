"""Compare short supply traces and optional captured WAVs for a paired backend test."""
import hashlib,json,sys,statistics as st,wave
from pathlib import Path
from math import ceil
sys.path.insert(0,'../../pipeline')
from windows import measure

def read(stamp):
    path=Path(f'../../pipeline/results/{stamp}-longcatS-w500-c3.jsonl')
    rows=list(map(json.loads,path.read_text().splitlines()))
    assert len(rows)==10
    for r in rows:
        assert r['finish']=='stop' and r['supply'] and r['cap_ms']==1100 and r['half_decoder']
        assert len(r['segments'])==len(r['blocks'])
        m=measure(r['blocks'],r['done'])
        assert m['windows']==r['windows'] and m['debt']==r['debt']
        r.update(stable=m['ttfw']+m['debt'],T3=m['marks']['3'],T6=m['marks']['6'])
    return rows

def audio(stamp,r):
    path=Path(sys.argv[3])/f"lc-{stamp}-c3-{r['idx']:02}.wav"
    with wave.open(str(path)) as f:
        assert f.getparams()[:3]==(1,2,24000)
        pcm=f.readframes(f.getnframes())
    assert hashlib.sha256(pcm).hexdigest()==r['sha256']
    return np.frombuffer(pcm,'<i2').astype(float)

old,new=sys.argv[1:3]
a,b=read(old),read(new)
for x,y in zip(a,b):
    for key in ('idx','id','input','answer','audio_ms','reference','steps','tts'):
        assert x[key]==y[key],key
    assert [s for _,s in x['segments']]==[s for _,s in y['segments']]
    assert [v[1:] for v in x['blocks']]==[v[1:] for v in y['blocks']]
for k in ('ttfw','stable','T3','T6','done','debt'):
    u,v=([r[k] for r in rows] for rows in (a,b))
    print(k,'P50/P90',*[f'{st.median(z):.1f}/{sorted(z)[ceil(len(z)*.9)-1]:.1f}' for z in (u,v)],'faster',sum(i>j for i,j in zip(u,v)))
print('max debt',max(r['debt'] for r in b),'max stable',max(r['stable'] for r in b))
if len(sys.argv)>3:
    import numpy as np
    corr=[];clip=0;db=[]
    for x,y in zip(a,b):
        u,v=audio(old,x),audio(new,y)
        assert len(u)==len(v)==sum(n for t,n,i in x['blocks'])
        clip+=int(np.sum(np.abs(v)>=32767))
        for _,n,i in x['blocks']:
            l,r=u[i:i+n],v[i:i+n]
            corr.append(float(np.corrcoef(l,r)[0,1]));db.append(abs(20*np.log10(np.std(l)/np.std(r))))
    print('packets',len(corr),'corr min/median',min(corr),st.median(corr),'max RMS delta dB',max(db),'clipped samples',clip)
