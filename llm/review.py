from pathlib import Path
import json,statistics as st,math
from sentence_chunker import SentenceChunker
for path in [next(Path('results/quality2').glob('*jsonl')),next(Path('results/tune').glob('*base-*jsonl'))]:
 rows=list(map(json.loads,path.read_text().splitlines())); orig=list(map(json.loads,next(Path('results').glob('Qwen3-4B*quality.jsonl')).read_text().splitlines()))
 if len(rows)==36:print('same',sum(a['answer']==b['answer'] for a,b in zip(rows,orig)))
 for r in rows:
  for strat in ['old','comma','guard']:
   c=SentenceChunker(6,30,16);text='';t=r['done'];s=r['answer']
   for ms,token in r['events']:
    text+=token;parts=c.push(token)
    if parts and strat!='guard':s=parts[0];t=r['phrase'];break
    if strat=='guard':
     stop=next((i for i,ch in enumerate(text) if i>=5 and ch in '。！？!?；;～~…\n'),None)
     if stop is not None:s=text[:stop+1];t=ms;break
     if text.startswith(('如果','假如','若是','不是','除非','只要','即使','虽然','要是','倘若')):continue
    if strat!='old':
     cuts=[i for i,ch in enumerate(text) if i>=3 and (ch=='，' or (ch==',' and (strat=='comma' or not text[i-1].isdigit())))]
     if cuts:s=text[:cuts[0]+1];t=ms;break
   r[strat]=(s,t)
  if r["guard"][0]==r["comma"][0]:r["guard"]=r["comma"]
  if r['comma'][0]!=r['guard'][0]:print(r['index'],r['guard'][0])
 for k in ('old','comma','guard'):
  v=sorted(r[k][1] for r in rows);print(k,st.median(v),v[math.ceil(len(v)*.9)-1],sum(r[k][1]<r['old'][1] for r in rows))
