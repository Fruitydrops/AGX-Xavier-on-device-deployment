from pathlib import Path
import json,statistics as st,math
from sentence_chunker import SentenceChunker

def first(r,n):
    c=SentenceChunker(6,30,16);text=''
    for ms,tok in r['events']:
        text+=tok
        if n==3:
            stop=next((i for i,ch in enumerate(text) if i>=5 and ch in '。！？!?；;～~…\n'),None)
            if stop is not None:return ms,text[:stop+1]
            if text.startswith(('如果','假如','若是','不是','除非','只要','即使','虽然','要是','倘若')):continue
        else:
            parts=c.push(tok)
            if parts:return ms,parts[0]
        if n:
            for i,ch in enumerate(text):
                if i>=n and (ch=='，' or (ch==',' and (n!=3 or not text[i-1].isdigit()))):return ms,text[:i+1]
    return r['done'],r['answer']

def pct(v):return round(st.median(v),1),sorted(v)[math.ceil(.9*len(v))-1]
for p in [Path('results/flash12.jsonl'),next(Path('results/tune').glob('*base-*jsonl'))]:
    rows=list(map(json.loads,p.read_text().splitlines()));assert [r['question'] for r in rows]==json.loads(Path('questions.json').read_text())
    assert all(''.join(t for _,t in r['events'])==r['answer'] for r in rows)
    print(p,'TTFT',pct([r['ttft'] for r in rows]))
    old=[first(r,0)[0] for r in rows]
    for n in [0,6,4,3]:
        a=[first(r,n) for r in rows];v=[t for t,s in a]
        print(n,pct(v),'len',st.median(len(s) for t,s in a),'faster',sum(t<b for t,b in zip(v,old)),'slower',sum(t>b for t,b in zip(v,old)))
        if n in (0,3):print(' | '.join(s for t,s in a))
