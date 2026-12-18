from recognize import *
for cut in (0,3):
    stem=sys.argv[1];out=[]
    path=Path(f'../../pipeline/results/{stem}-longcatS-w500-c{cut}.jsonl')
    for r in map(json.loads,path.read_text().splitlines()):
        i=r['idx'];ref=''.join(x[1] for x in r['segments']).replace('100%','百分之百')
        with wave.open(f'/dev/shm/lc-{stem}-c{cut}-{i:02}.wav') as f:pcm=f.readframes(f.getnframes())
        assert hashlib.sha256(pcm).hexdigest()==r['sha256']
        x=np.frombuffer(pcm,'<i2').astype('f')/32768
        s=rec.create_stream();s.accept_waveform(24000,x);rec.decode_stream(s);hyp=s.result.text
        d=distance(clean(ref),clean(hyp));out.append(dict(idx=i,ref=ref,hyp=hyp,edits=d,chars=len(clean(ref))))
    print(cut,'edits',sum(r['edits'] for r in out),'/',sum(r['chars'] for r in out))
    Path(f'results/{stem}-c{cut}-asr.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in out))
