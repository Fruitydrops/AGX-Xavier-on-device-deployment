import threading,time,json,sys,os,wave
from pathlib import Path
import numpy as np
from LLMInteraction.config.settings import load_dashscope_env,load_settings
from LLMInteraction.backends.asr.dashscope import DashScopeASR
load_dashscope_env();cfg=load_settings()['asr'];root=Path('live-sweep');clock=time.monotonic

def one(limit,idx,gap,x,end,ref):
 a=DashScopeASR(dict(cfg,turn_detection_silence_ms=limit));s=a._client().audio.realtime.connect(model=a.model);s.connect();ready=threading.Event();events=[];ack=[];fail=[]
 def receive():
    try:
     for ev in s.events():
        kind=ev.get('type','')
        if kind=='session.updated':
            ack.append(ev.get('session',{}).get('turn_detection'));ready.set()
        elif kind=='error':fail.append(ev.get('error',{}).get('code'));ready.set();break
        elif kind.endswith('transcription.completed'):
            events.append([round(1000*(clock()-start)-end/16,1),ev.get('transcript','')])
    except Exception as e:pass
 try:
    s.update_session(output_modalities=['text'],enable_input_audio_transcription=True,enable_turn_detection=True,turn_detection_threshold=.4,turn_detection_silence_duration_ms=limit,transcription_params={'language':'zh','sample_rate':16000,'input_audio_format':'pcm'})
    th=threading.Thread(target=receive,daemon=True);th.start();assert ready.wait(10) and not fail,fail
    data=np.pad((np.clip(x,-1,1)*32767).astype('<i2'),(0,32000));start=clock()
    for j in range(640,len(data),640):
        time.sleep(max(0,start+j/16000-clock()));s.append_audio(data[j-640:j].tobytes())
        if events and events[-1][0]>=0 and j>end:break
    time.sleep(.12)
    print(json.dumps(dict(limit=limit,idx=idx,gap=gap,ack=ack,ref=ref,events=events,errors=fail),ensure_ascii=False),flush=True)
 finally:s.close()

def pair(i,g):
 a=np.load(root/f'input{i}.npy');b=np.load(root/f'input{5 if i==0 else 3}.npy');a=a[:np.flatnonzero(abs(a)>.01)[-1]+1];b=b[np.flatnonzero(abs(b)>.01)[0]:];x=np.r_[a,np.zeros(g*16),b];return x,int(np.flatnonzero(abs(x)>.01)[-1]+1),'你好我叫小明' if i==0 else '我叫什么名字你能听到我说话吗'
for limit in ([700] if "--700" in sys.argv else [300,500,700]):
 if sys.argv[1]=='probe':one(limit,0,1000,*pair(0,1000));continue
 for i in range(1,11):
    f=root/'aishell10'/f'{i:02}';r=json.loads(f.with_suffix('.speech-end.json').read_text());
    with wave.open(str(f)+'.wav') as w:x=np.frombuffer(w.readframes(w.getnframes()),'<i2').astype('f')/32768
    one(limit,i,-1,x,r['speech_end_sample'],r['text'])
 for g in [0,*range(200,801,50),1000]:
    for i in (0,6):one(limit,i,g,*pair(i,g))
