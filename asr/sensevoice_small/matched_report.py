import json,re,math,statistics,sys
from pathlib import Path
norm=lambda s:re.sub(r'\W','',s.lower())
for path in map(Path,sys.argv[1:]):
    rows=list(map(json.loads,path.read_text().splitlines()));print(path,len(rows))
    for r in rows:
        if 'events' in r:
            assert r['ack'][0]['silence_duration_ms']==r['limit']
            r['input']=r['events'][0][1] if r['events'] else ''
            r['asr_ms']=r['events'][0][0] if r['events'] else None
            r['reference']=r['ref']
        r['exact']=norm(r['reference'])==norm(r['input'])
        r['cut']=r['asr_ms'] is not None and (r['asr_ms']<0 or len(r.get('events',[]))>1)
    for limit in (300,500,700,720):
        a=[x for x in rows if x['limit']==limit and x['gap']==-1]
        b=[x for x in rows if x['limit']==limit and x['gap']>=0]
        if not a:continue
        v=sorted(x['asr_ms'] for x in a if x['asr_ms'] is not None and not x['cut'])
        print(limit,'n',len(a),'valid',len(v),'P50/P90',round(statistics.median(v),1) if v else '-',v[math.ceil(.9*len(v))-1] if v else '-', 'exact',sum(x['exact'] for x in a),'errors',[(x['idx'],x['input']) for x in a if not x['exact']])
        print('pause n',len(b),'cuts',sum(x['cut'] for x in b),'first exact',sum(x['exact'] for x in b),'missing',sum(not x['input'] for x in b),'cuts by gap',[(g,sum(x['cut'] for x in b if x['gap']==g)) for g in sorted(set(x['gap'] for x in b)) if any(x['cut'] for x in b if x['gap']==g)])
        if b and 'events' in b[0]:print('all events exact',sum(norm(''.join(e[1] for e in x['events']))==norm(x['ref']) for x in b))
