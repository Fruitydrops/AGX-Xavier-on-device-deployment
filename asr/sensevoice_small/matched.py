from runtime import *

threshold=int(sys.argv[3]) if __name__ == "__main__" else 500
from endpoint import quiet
def feed(s,x):
    s.accept_waveform(16000,x)
    while rec.is_ready(s):rec.decode_stream(s)
def run(i,g=-1):
    row=refs[i-1];end=int(row['speech_end_sample'])
    with wave.open(str(root/'audio'/f'{i:02}.wav')) as f:
        assert (f.getframerate(),f.getsampwidth(),f.getnchannels())==(16000,2,1)
        a=np.frombuffer(f.readframes(f.getnframes()),'<i2').astype('f')/32768
    if g>=0:
        u=0 if i==1 else 6
        y=np.load(root/'extra'/f'input{u}.npy');z=np.load(root/'extra'/f'input{5 if u==0 else 3}.npy')
        a=np.r_[y[:np.flatnonzero(abs(y)>.01)[-1]+1],np.zeros(g*16),z[np.flatnonzero(abs(z)>.01)[0]:]].astype('f')
        end=int(np.flatnonzero(abs(a)>.01)[-1]+1)
        row=dict(id=str(u),reference='你好我叫小明' if u==0 else '我叫什么名字你能听到我说话吗')
    a=np.pad(a,(0,32000));sil=0;started=False;draft=None;attempts=0
    s=rec.create_stream();t=clock()
    for j in range(640,len(a),640):
        time.sleep(max(0,t+j/16000-clock()));x=a[j-640:j]
        if quiet(x):sil+=40
        else:
            started=True;sil=0
            if draft is not None:
                draft=None;s=rec.create_stream()
                if model=='para':feed(s,a[:j-640])
        if draft is None:
            if model=='para':feed(s,x)
            if started and sil>=120 and j>=8000:
                attempts+=1
                if model=='para':
                    feed(s,np.zeros((720-sil+500)*16,'f'));s.input_finished()
                    while rec.is_ready(s):rec.decode_stream(s)
                    draft=rec.get_result(s)
                else:
                    s.accept_waveform(16000,a[:j]);rec.decode_stream(s);draft=s.result.text
                ready=(clock()-t)*1000-end/16
        if draft and sil>=threshold and (j+640>(clock()-t)*16000 or j+640>=len(a)):
            return dict(limit=threshold,gap=g,idx=i if g<0 else u,id=row['id'],reference=row['reference'],input=draft,asr_ms=(clock()-t)*1000-end/16,ready_ms=ready,attempts=attempts,cut_ms=(j-end)/16)
    return dict(limit=threshold,gap=g,idx=i if g<0 else u,input='',reference=row['reference'],asr_ms=None,cut_ms=None)

if __name__ == "__main__":
    run(10)
    for threshold in ([700] if "--700" in sys.argv else [300,500,700]):
        for i in range(1,11):print(json.dumps(run(i),ensure_ascii=False),flush=True)
        for g in [0,*range(200,801,50),1000]:
            for i in (1,7):print(json.dumps(run(i,g),ensure_ascii=False),flush=True)
