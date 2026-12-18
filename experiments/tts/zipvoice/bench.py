"""Batch-one graph timing, synthetic tokens/prompt features, real decoder weights."""
import json, os, sys, threading, time, urllib.request, statistics
from pathlib import Path
import numpy as np
import onnxruntime as ort

root=Path(os.environ.get('FF_ZIP_ROOT','/dev/shm/ffzip'))
clock=time.perf_counter
key=Path(os.environ['AGX_KEY_FILE']).read_text().strip() if 'AGX_KEY_FILE' in os.environ else None
def stream(times):
    body=dict(prompt='请详细介绍上海的历史地理和文化，分十点回答。',n_predict=256,ignore_eos=True,temperature=0,cache_prompt=True,stream=True)
    req=urllib.request.Request('http://127.0.0.1:8184/completion',json.dumps(body).encode(),{'Authorization':'Bearer '+key,'Content-Type':'application/json'})
    with urllib.request.urlopen(req,timeout=90) as resp:
        for line in resp:
            if line.startswith(b'data: ') and not json.loads(line[6:])['stop']:
                times.append(clock())
                if halt.is_set():break

def session(name,cpu=False):
    opt=ort.SessionOptions();opt.intra_op_num_threads=2;opt.log_severity_level=3
    opt.add_session_config_entry('session.intra_op.allow_spinning','0')
    providers=['CPUExecutionProvider'] if cpu else [('CUDAExecutionProvider',{'cudnn_conv_algo_search':'HEURISTIC'}),'CPUExecutionProvider']
    s=ort.InferenceSession(str(root/(name+'.onnx')),opt,providers=providers)
    assert cpu or s.get_providers()[0]=='CUDAExecutionProvider'
    print(name,[(x.name,x.shape,x.type) for x in s.get_inputs()]);return s

def istft(mag,x,y):
    frames=np.fft.irfft((mag*(x+1j*y))[0].T,axis=-1)
    w=np.hanning(1025)[:-1];n=256*(len(frames)-1)+1024
    out=np.zeros(n);norm=np.zeros(n)
    for i,f in enumerate(frames):
        sl=slice(256*i,256*i+1024);out[sl]+=f*w;norm[sl]+=w*w
    return out[512:-512]/norm[512:-512]

def run(steps):
    start=clock();text=enc.run(None,inputs)[0];a=clock()
    x=noise.copy();assert x.shape==text.shape,(x.shape,text.shape)
    half=name=="half"
    if half:text=text.astype("e");x=x.astype("e")
    speech=prompt.astype(x.dtype)
    for i in range(steps):
        v=dec.run(None,dict(t=np.array(i/steps,x.dtype),x=x,text_condition=text,speech_condition=speech,guidance_scale=np.array(1.,x.dtype)))[0]
        x+=v/steps
    b=clock();spec=voc.run(None,dict(mels=np.ascontiguousarray(x[:,ref_frames:,:].astype("f").transpose(0,2,1)/.1)));c=clock()
    pcm=istft(*spec);end=clock();assert np.isfinite(pcm).all() and len(pcm)==(target_frames-1)*256
    return [round(1000*(r-l),2) for l,r in [(start,a),(a,b),(b,c),(c,end),(start,end)]],start,end

if __name__ == "__main__":
    ref_tokens=int(os.getenv('REF_TOKENS',36))
    target_tokens=int(os.getenv('TARGET_TOKENS',30))
    assert ref_tokens%6==target_tokens%6==0
    ref_frames=ref_tokens*47//6
    target_frames=target_tokens*47//6
    rng=np.random.default_rng(18)
    inputs=dict(tokens=rng.integers(1,50,(1,target_tokens)),prompt_tokens=rng.integers(1,50,(1,ref_tokens)),prompt_features_len=np.array(ref_frames,'int64'),speed=np.array(1.,'f'))
    noise=rng.standard_normal((1,ref_frames+target_frames,100)).astype('f');prompt=noise.copy();prompt[:,ref_frames:]=0
    halt=threading.Event()
    enc=session('text_encoder',True);voc=session('vocos')
    for name in sys.argv[1:]:
        dec=session(name);print('warm',run(4)[0]);run(4)
        with open('results/'+f'{name}-{ref_tokens}-{target_tokens}-'+time.strftime('%H%M%S')+'.jsonl','x') as out:
            for active in [False,True]:
                for steps in [4,8]:
                    rows=[]
                    for rep in range(5):
                        times=[]
                        if active:
                            halt.clear();worker=threading.Thread(target=stream,args=(times,));worker.start()
                            while len(times)<6:
                                if not worker.is_alive():raise RuntimeError('Qwen not streaming')
                                time.sleep(.002)
                        try:values,start,end=run(steps)
                        finally:
                            if active:halt.set();worker.join()
                        count=sum(start<=t<=end for t in times)
                        if active:assert count and len(times)<256
                        rows.append(values);print(json.dumps(dict(graph=name,ref_frames=ref_frames,target_frames=target_frames,active=active,steps=steps,ms=values,tokens=count)),file=out,flush=True)
                    print(name,active,steps,'median',np.median(rows,axis=0),'totals', [r[-1] for r in rows])
        del dec
