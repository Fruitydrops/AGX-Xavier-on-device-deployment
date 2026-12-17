import csv, json, sys, wave, resource, time
from pathlib import Path
import numpy as np, sherpa_onnx as sh
clock=time.perf_counter
root=Path('../models/asr')
model,nt=sys.argv[1:3];n=int(nt)
refs=list(csv.DictReader(open('aishell10-endpoint.csv')))[:10]
start=clock()
if model=='para':
    rec=sh.OnlineRecognizer.from_paraformer(tokens=str(root/'tokens.txt'),encoder=str(root/'encoder.int8.onnx'),decoder=str(root/'decoder.int8.onnx'),num_threads=n)
else:
    rec=sh.OfflineRecognizer.from_sense_voice(model=str(root/'sense/model.int8.onnx'),tokens=str(root/'sense/tokens.txt'),num_threads=n,language='zh',use_itn=False)
load=clock()-start
threshold=int(sys.argv[3]);floor=10**(-55/20)
def quiet(x):
    p=np.mean(x*x)
    return p<floor**2 or (p<(4*floor)**2 and np.mean((x[1:]-.97*x[:-1])**2)<(floor/6)**2)
def feed(s,x):
    s.accept_waveform(16000,x)
    while rec.is_ready(s):rec.decode_stream(s)
def run(i):
    row=refs[i-1];end=int(row['speech_end_sample'])
    with wave.open(str(root/'audio'/f'{i:02}.wav')) as f:
        assert (f.getframerate(),f.getsampwidth(),f.getnchannels())==(16000,2,1)
        a=np.frombuffer(f.readframes(f.getnframes()),'<i2').astype('f')/32768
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
        if draft and sil>=threshold:
            return dict(id=row['id'],reference=row['reference'],input=draft,asr_ms=(clock()-t)*1000-end/16,ready_ms=ready,attempts=attempts,cut_ms=(j-end)/16)
    raise RuntimeError(i)
run(10)
for i in range(1,11):print(json.dumps(run(i),ensure_ascii=False),flush=True)
