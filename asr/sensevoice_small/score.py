from report import dist
from pathlib import Path
import re,json
norm=lambda t:re.sub(r'\W','',t.lower())
archives=Path('../../experiments/asr').glob('*/results')
for p in sorted(p for folder in [Path('results'),*archives] for p in folder.glob('*stress*.jsonl')):
    rows=list(map(json.loads,p.read_text().splitlines()));print(p.name,len(rows))
    for g in dict.fromkeys(x['group'] for x in rows):
        a=[x for x in rows if x['group']==g];ds=[dist(norm(x['reference']),norm(x['input'])) for x in a]
        print(g,ds.count(0),len(ds),sum(ds),sum(len(norm(x['reference'])) for x in a),[x['input'] for x in a if g in ['english','mixed'] or norm(x['reference'])!=norm(x['input'])][:4])
