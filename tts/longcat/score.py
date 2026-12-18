from recognize import *
folder,log=map(Path,sys.argv[1:]);lines=Path('sentences.txt').read_text().splitlines()
ref_ids=[6,6,7,8,9,10,4,6,7,8,9,10]
ms={int(i):float(v) for i,v in re.findall(r'request\.line_(\d+)\.wall_ms ([0-9.]+)',log.read_text())}
rows=[]
for i,(idx,text) in enumerate(zip(ref_ids,lines),1):
    path=folder/f'line_{i}.wav'
    with wave.open(str(path)) as f:
        assert f.getparams()[:3]==(1,2,24000)
        pcm=f.readframes(f.getnframes())
    x=np.frombuffer(pcm,'<i2').astype('f')/32768
    assert len(x)>0 and np.std(x)>.001
    s=rec.create_stream();s.accept_waveform(24000,x);rec.decode_stream(s);hyp=s.result.text
    d=distance(clean(text),clean(hyp));duration=len(x)/24
    rows.append(dict(i=i,idx=idx,text=text,hyp=hyp,edits=d,ms=ms[i],audio_ms=duration,rtf=ms[i]/duration,rms_db=20*math.log10(np.std(x)),clip=float(np.mean(abs(x)>=.9999)),sha=hashlib.sha256(pcm).hexdigest()))
    print(i,idx,round(ms[i]),round(duration),round(ms[i]/duration,3),hyp)
for part in [rows[1:6]+rows[7:],rows[1:7]]:
    print('N',len(part),'median ms',st.median(r['ms'] for r in part),'RTF',sum(r['ms'] for r in part)/sum(r['audio_ms'] for r in part),'edits',sum(r['edits'] for r in part),'/',sum(len(clean(r['text'])) for r in part))
log.with_suffix('.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rows))
