import json,statistics as st
from pathlib import Path
for p in sorted(Path('results').glob('*.jsonl')):
    rows=list(map(json.loads,p.read_text().splitlines()))
    if len(rows)!=20:continue
    for active in (False,True):
        for steps in (4,8):
            group=[r for r in rows if r['steps']==steps and r['active']==active]
            assert len(group)==5
            print(p.stem,active,steps,[round(st.median(c),1) for c in zip(*(r['ms'] for r in group))], 'token events', [r['tokens'] for r in group])
