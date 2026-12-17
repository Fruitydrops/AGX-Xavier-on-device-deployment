"""Compare PCM timing with a fixed 6-thread original-cut baseline."""
from pathlib import Path
from statistics import median
import sys,json

def rows(path):return list(map(json.loads,Path(path).read_text().splitlines()))
def times(r):
    offset=r['segments'][0][0] if 'segments' in r else 0
    return [r['first']-offset,r['ttfw']-offset,r['marks']['3']-offset,r['done']-offset]
base=rows('results/20261217-192059-d6-w500-c0.jsonl')
for p in sys.argv[1:]:
    other=rows(p)
    assert len(base)==len(other) and all(a['idx']==b['idx'] for a,b in zip(base,other))
    same=[(a,b) for a,b in zip(base,other) if a['sha256']==b['sha256']]
    print(p,'same PCM',len(same),'of',len(base),'ms after first phrase: first,window,3s,EOF')
    if not same:continue
    for label,seq in [('before',[times(a) for a,b in same]),('after',[times(b) for a,b in same]),('paired delta',[[y-x for x,y in zip(times(a),times(b))] for a,b in same])]:
        print(label,*[round(median(k),1) for k in zip(*seq)])
