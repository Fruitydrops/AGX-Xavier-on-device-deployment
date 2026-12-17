import json,sys,statistics as st,math
from pathlib import Path
from windows import measure

def show(path):
    rows=list(map(json.loads,path.read_text().splitlines()))
    if not rows:return
    cloud=rows[0].get('route')=='api'
    if cloud:rows=[r for r in rows if r['idx'] and not r['early_endpoint']]
    if 'asr_ms' not in rows[0] and 'source' not in rows[0]:rows=rows[1:]
    for r in rows:
        metrics=measure(r['blocks'],r['done'],r.get('rate',24000))
        if 'ttfw' in r:assert all(r[k]==v for k,v in metrics.items())
        r.update(metrics)
        if cloud:r.update(token=r['ttft'],phrase=r['parts'][0][0])
        elif 'asr_ms' in r:
            r.update(token=r['events'][0][0],phrase=r['segments'][0][0],llm_wait=r['events'][0][0]-r['asr_ms'])
        r['next']=r['windows'][1]-r['ttfw'] if len(r['windows'])>1 else None
    print(path.name,len(rows),'normal/short/burst',*[sum(r['mode']==k for r in rows) for k in ('normal','short','burst')])
    for k in ['prime','asr_ms','llm_wait','token','phrase','first','ttfw','next','debt','done']:
        v=sorted(r[k] for r in rows if r.get(k)!=None)
        if v:print(k,len(v),round(st.median(v),1),round(v[math.ceil(.9*len(v))-1],1))
    for k in ('1','1.4','3','6'):
        v=sorted(r['marks'][k] for r in rows if k in r['marks'])
        if v:print('T'+k,len(v),round(st.median(v),1),round(v[math.ceil(.9*len(v))-1],1))
    if not cloud and 'asr_ms' in rows[0]:print('ASR exact',sum(r['reference']==r['input'] for r in rows),'LLM stop',sum(r['finish']=='stop' for r in rows),'late cadence',sum(r['debt']>0 for r in rows))
if __name__=='__main__':
    for p in sys.argv[1:]:show(Path(p))
