import csv, json, math, statistics as st
from pathlib import Path
base=Path(__file__).resolve().parent
old=list(csv.DictReader((base/'conversation-06.csv').open(encoding='utf-8-sig')))
print('Model | Decode tok/s | TTFT P50 ms | Phrase P50 ms | Phrase P90 ms | Precompute P50 ms')
print('---|---:|---:|---:|---:|---:')
def show(name, rows, speed='—', field='phrase'):
    assert len(rows)==12
    def values(k):return sorted(float(x[k]) for x in rows if x.get(k) not in (None,''))
    def med(k):return round(st.median(values(k)),2) if values(k) else '—'
    print(name,speed,med('ttft'),med(field),values(field)[10],med('prime_ms'),sep=' | ')
for name,run,route in [('RK3588 0.6B Q8','paired-uq_46sb1','local'),('Cloud API','paired-kbunqb3w','api')]:
    show(name,[x for x in old if x['route']==route and x['run']==run])
root=base/'results'
archives=(base.parents[1]/'experiments/llm').glob('*/results')
for p in sorted(p for folder in [root,*archives] for p in folder.glob('*-followup-*-prefix.jsonl')):
    model=p.name.split('-followup-')[0]
    bench=json.loads(sorted(p.parent.glob(model+'-gpu-*.json'))[-1].read_text())
    speed=round(next(x['avg_ts'] for x in bench if x['n_gen']==128 and not x['n_prompt']),2)
    show(model,[json.loads(l) for l in p.read_text().splitlines()],speed)
for p in sorted(root.glob('*-trace.jsonl')):
    rows=[json.loads(l) for l in p.read_text().splitlines()]
    for field in ('phrase','early'):
        show(p.stem+' '+field,rows,field=field)
