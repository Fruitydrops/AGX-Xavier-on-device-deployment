from runtime import *
rng=np.random.default_rng(482)
e=root/'extra'
def recognize(x):
    s=rec.create_stream();t=clock()
    if model=='para':
        for j in range(0,len(x),640):
            s.accept_waveform(16000,x[j:j+640]);
            while rec.is_ready(s):rec.decode_stream(s)
        s.accept_waveform(16000,np.zeros(16000,'f'));s.input_finished()
        while rec.is_ready(s):rec.decode_stream(s)
        text=rec.get_result(s)
    else:
        s.accept_waveform(16000,x);rec.decode_stream(s);text=s.result.text
    return text,round(1000*(clock()-t),1)
def emit(group,i,x,ref):
    text,ms=recognize(x.astype('f'))
    print(json.dumps(dict(group=group,i=i,reference=ref,input=text,ms=ms),ensure_ascii=False),flush=True)
def wav(path):
    with wave.open(str(path)) as f:
        assert f.getframerate()==16000 and f.getnchannels()==1 and f.getsampwidth()==2
        return np.frombuffer(f.readframes(f.getnframes()),'<i2').astype('f')/32768
clips=[np.load(e/f'input{i}.npy',allow_pickle=False).astype('f') for i in range(12)]
texts=[x['expected'] for x in json.loads((e/'endpoints.json').read_text()) if x['case']=='normal'][:12]
recognize(clips[0])
for i,r in enumerate(refs):
    x=wav(root/'audio'/f'{i+1:02}.wav');z=rng.normal(size=len(x));x=x+z*np.std(x)/np.std(z)/10**.5
    emit('noise10dB',i,x,r['reference'])
for i,x in enumerate(clips):emit('short',i,x,texts[i])
for i,j in [(0,5),(6,3),(7,9),(4,1)]:
    a,b=clips[i],clips[j];a=a[:np.flatnonzero(abs(a)>.01)[-1]+1];b=b[np.flatnonzero(abs(b)>.01)[0]:]
    emit('pause520',i,np.r_[a,np.zeros(8320),b],texts[i]+texts[j])
en=wav(e/'asr-continuous-en-3s.wav');ref='please tell me what this robot can do for me'
emit('english',0,en,ref);emit('mixed',0,np.r_[clips[0],en],texts[0]+ref)
