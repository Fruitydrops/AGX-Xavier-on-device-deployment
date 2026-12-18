"""Matched completion and delivery metrics. Pass local trace timestamps."""
import json, sys
from pathlib import Path
from statistics import median as med
root=Path(__file__).resolve().parents[3]/'pipeline/results'
def rows(name):
    path=root/f'{name}-w500-c3.jsonl'
    return {r['idx']:r for r in map(json.loads,path.read_text().splitlines()) if r['idx']}
api=rows('cloud')
base=None
for name in sys.argv[1:]:
    local=rows(name+'-longcatS')
    assert sorted(api)==sorted(local)==list(range(1,11))
    ids=[i for i in api if api[i].get('T6') and local[i]['marks'].get('6')]
    print(name,'API vs local: P50, difference of P50, paired median delta',ids)
    for k in ('T6','done','tail'):
        def value(r):
            t=r['T6'] if 'T6' in r else r['marks']['6']
            return {'T6':t,'done':r['done'],'tail':r['done']-t}[k]
        a,b=([value(g[i]) for i in ids] for g in (api,local))
        print(k,*[round(x,1) for x in (med(a),med(b),med(b)-med(a),med(y-x for x,y in zip(a,b)))])
    base=base or local
    print('identical inputs/answers/segments',sum(all(base[i][k]==r[k] for k in ('input','answer')) and [x[1] for x in base[i]['segments']]==[x[1] for x in r['segments']] for i,r in local.items()))
    def metrics(r):
        assert r['finish']=='stop'
        return [r['events'][0][0]-r['asr_ms'],r['segments'][0][0]-r['asr_ms'],r['llm_done']-r['asr_ms']-sum(r['pauses']),r['ttfw'],r['ttfw']+r['debt'],r['marks']['3'],r['marks']['6'],r['done']]
    for key,z in zip('ttft first_text llm_active ttfw stable T3 T6 done'.split(),zip(*map(metrics,local.values()))):print(key,round(med(z),1),sorted(z)[8])
