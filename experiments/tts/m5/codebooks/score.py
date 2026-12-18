import wave,json,re,sys,statistics as st
from pathlib import Path
import numpy as np
import sherpa_onnx as sh
root=Path('../../../../models/asr/sense')
rec=sh.OfflineRecognizer.from_sense_voice(model=str(root/'model.int8.onnx'),tokens=str(root/'tokens.txt'),num_threads=4,language='zh',use_itn=False)
def dist(a,b):
    v=list(range(len(b)+1))
    for i,x in enumerate(a):
        u=[i+1]
        for j,y in enumerate(b):u.append(min(u[-1]+1,v[j+1]+1,v[j]+(x!=y)))
        v=u
    return v[-1]
def norm(t):return re.sub(r'\W','',t.lower().replace('24','二十四'))
folder=Path(sys.argv[1]);out=Path('results/transcripts.jsonl').open('x')
for key in ['B16','A12','A8','A6','A4','B12','B8','B6']:
    rows=list(map(json.loads,Path('results',key+'.jsonl').read_text().splitlines()))[1:];edits=[];total=0;valid=[]
    for r in rows:
        if 'error' in r:continue
        valid.append(r);i=r['idx'];ref=''.join(r['segments']);p=folder/f'{i:02}-{key}.wav'
        with wave.open(str(p)) as f:x=np.frombuffer(f.readframes(f.getnframes()),'<i2').astype('f')/32768
        s=rec.create_stream();s.accept_waveform(24000,x);rec.decode_stream(s);text=s.result.text
        d=dist(norm(text),norm(ref));edits.append(d);total+=len(norm(ref))
        print(json.dumps(dict(idx=i,key=key,ref=ref,text=text,edits=d,audio_ms=r['audio_ms'],rms_db=round(20*np.log10(max(1e-9,np.std(x))),1)),ensure_ascii=False),file=out,flush=True)
    print(key,'valid',len(valid),'exact',edits.count(0),'edits',sum(edits),total,'duration',round(sum(r['audio_ms'] for r in valid)))
    if key.startswith('B'):
        for name,rs in [('frozen',[r for r in valid if r['idx']<=5]),('all',valid)]:
            if not rs:continue
            stages=[p for r in rs for p in r['parts']];n=sum(p['frames'] for p in stages)
            print(name,'n',len(rs),'RTF',round(sum(r['done'] for r in rs)/sum(r['audio_ms'] for r in rs),3),'depth/frame',round(1000*sum(p['depth_s'] for p in stages)/n,2),'ttfw',round(st.median(r['ttfw'] for r in rs)), 'first',round(st.median(r['first'] for r in rs)), 'burst',sum(r['mode']=='burst' for r in rs))
