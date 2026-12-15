"""Replay identical streamed text events. Change only the first comma trigger."""
import json, statistics, sys
from pathlib import Path
from sentence_chunker import SentenceChunker
med=statistics.median
def first(row,minimum):
    text=''; chunker=SentenceChunker(6,30,16)
    for ms,token in row['events']:
        text+=token
        orig=chunker.push(token)
        if orig:return row['phrase'],orig[0]
        for i,ch in enumerate(text):
            if ch in '，,' and i>=minimum: return ms,text[:i+1]
    return row['phrase'],row['answer']
print('historical P50/P90 phrase ms: RK3588 Q8 307/530; API 338.5/392')
for f in map(Path,sys.argv[1:]):
    rows=list(map(json.loads,f.read_text().splitlines())); assert len(rows)==12
    print(f.name, 'TTFT', med(r['ttft'] for r in rows),'server tok/s median',round(med(r['timings']['predicted_per_second'] for r in rows),2))
    for minimum in [999,6,4,3]:
        a=[first(r,minimum) for r in rows];v=sorted(t for t,_ in a)
        print(minimum,round(med(v),1),v[10],sum(t<r['phrase'] for (t,_),r in zip(a,rows)))
        if minimum==3 and 'tune' not in str(f):print([s for (t,s),r in zip(a,rows) if t<r['phrase']])
