import re,csv,json,statistics as st,sys
rows=list(csv.DictReader(open('aishell10-endpoint.csv')))
def dist(a,b):
    v=list(range(len(b)+1))
    for i,x in enumerate(a):
        u=[i+1]
        for j,y in enumerate(b):u.append(min(u[-1]+1,v[j+1]+1,v[j]+(x!=y)))
        v=u
    return v[-1]
def show(label,r,k):
    assert len(r)==10
    norm=lambda s:re.sub(r'\W','',s.lower())
    d=[dist(norm(x['input']),norm(x['reference'])) for x in r];v=sorted(float(x[k]) for x in r)
    print(label,'exact',d.count(0),'edits',sum(d),'/',sum(len(norm(x['reference'])) for x in r),k,round(st.median(v),1),round(v[8],1))
    if k=='tail_ms':print('RTF',round(sum(x['ms'] for x in r)/sum(x['audio_ms'] for x in r),3),'RSS',round(r[-1]['rss_mb']),'peak',round(max(x['peak_ms'] for x in r)))
    if label!='control':print([(i+1,x['input'],x['reference']) for i,x in enumerate(r) if d[i]])
if __name__=="__main__":
 for m in ['api2','control','filtered']:show(m,[x for x in rows if x['mode']==m],'asr_ms')
for f in sys.argv[1:]:
 if "stress" in f or "matched" in f:continue
 show(f,list(map(json.loads,open(f))),'asr_ms' if '-live' in f else 'tail_ms')
