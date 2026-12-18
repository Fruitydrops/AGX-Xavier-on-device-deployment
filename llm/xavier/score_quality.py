"""Score exact outputs and print open-ended differences for inspection."""
import sys,json,statistics,re
from pathlib import Path
from collections import Counter

def score(r):
    s=r['answer'].strip()
    if r['expected'] is None:return None
    return r['finish']=='stop' and s==r['expected']

def sentences(s):return len([p for p in re.split('[。？！!?\\n]+',s) if p.strip()])

def load(file):
    rows=list(map(json.loads,Path(file).read_text().splitlines()))
    assert len(rows)==80 and [r['idx'] for r in rows]==list(range(1,81))
    return rows

if __name__=='__main__':
    runs=[load(path) for path in sys.argv[1:]]
    for name,rows in zip(sys.argv[1:],runs):
        print(name,Counter(r['finish'] for r in rows))
        print('exact',sum(score(r) for r in rows[:60]),Counter(r['group'] for r in rows if score(r)))
        print('open/replay >3 sentences', [r['idx'] for r in rows[60:] if sentences(r['answer'])>3], 'empty',sum(not r['answer'].strip() for r in rows))
        print('open/replay decode median t/s',round(statistics.median(r['tps'] for r in rows[60:]),2))
    for group in ('all','objective','replay','open'):
        a=[rows if group=='all' else rows[:60] if group=='objective' else [r for r in rows if r['group']==group] for rows in runs]
        print(group,'same as first', [sum(x['answer']==y['answer'] for x,y in zip(a[0],b)) for b in a])
    for rs in zip(*runs):
        x=rs[0]
        assert all(all(x[k]==r[k] for k in ('group','history','question','expected','idx')) for r in rs)
        if score(x) is None or not all(map(score,rs)):
            print(x['idx'],x['question'],x['expected'])
            for ans in dict.fromkeys(r['answer'] for r in rs):print(''.join(str(i) for i,r in enumerate(rs) if r['answer']==ans),repr(ans))
