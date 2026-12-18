from runtime import *

def run(i):
    row=refs[i-1];end=int(row['speech_end_sample'])
    with wave.open(str(root/'audio'/f'{i:02}.wav')) as f:
        assert (f.getframerate(),f.getsampwidth(),f.getnchannels())==(16000,2,1)
        a=np.frombuffer(f.readframes(f.getnframes()),'<i2').astype('f')/32768
    a=np.pad(a,(0,16000))[:end+4800]
    t=clock();s=rec.create_stream();peak=0
    if model=='para':
        for j in range(0,len(a),320):
            tick=clock();s.accept_waveform(16000,a[j:j+320])
            while rec.is_ready(s):rec.decode_stream(s)
            peak=max(peak,clock()-tick)
        last=clock();s.accept_waveform(16000,np.zeros(16000,'f'));s.input_finished()
        while rec.is_ready(s):rec.decode_stream(s)
        text=rec.get_result(s)
    else:
        last=t;s.accept_waveform(16000,a);rec.decode_stream(s);text=s.result.text
    now=clock();return dict(id=row['id'],reference=row['reference'],input=text,ms=(now-t)*1000,tail_ms=(now-last)*1000,peak_ms=peak*1000,audio_ms=len(a)/16,load_s=load,rss_mb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024)
run(10)
for i in range(1,11):print(json.dumps(run(i),ensure_ascii=False),flush=True)
