"""Compare only matched multi-token output, excluding prefill and first token."""
from score_quality import load
import sys,statistics
runs=list(map(load,sys.argv[1:]))
for minimum in (2,10):
    rows=[rs for rs in zip(*runs) if all((r['answer'],r['tokens'],r['finish'])==(rs[0]['answer'],rs[0]['tokens'],'stop') for r in rs) and rs[0]['tokens']>=minimum]
    print('min tokens',minimum,'matched',len(rows))
    for rr in zip(*rows):
        n=sum(r['tokens']-1 for r in rr);ms=sum(r['decode_ms'] for r in rr)
        print(n,'tokens',round(ms,1),'ms',round(n*1000/ms,2),'token/s', 'server median',round(statistics.median(r['tps'] for r in rr),2))
