import os,sys,time,wave,json,hashlib,queue
from pathlib import Path
import numpy as np
import rk_stages as stages
from voice import Voice
from windows import measure
clock=time.perf_counter
cb=Path(os.environ['CB']);save=cb/'audio';save.mkdir(exist_ok=True)
root=Path('../../../models/m5');dest=Path('codebooks/results')
rows=list(map(json.loads,Path('speech-cpu.jsonl').read_text().splitlines()))
rows.extend(dict(segments=[t]) for t in ['你好呀，今天过得怎么样？','今天天气很好，我们一起出去走走吧。','安全真的是移动支付的第一属性吗？','给孩子买儿童电话手表有必要吗？','保持好奇，多尝试新事物。'])
refs=list(map(json.loads,next(Path('results').glob('m5-repeatkvspin-*.jsonl')).read_text().splitlines()))
# Only the codec path changes at initialization. Warm with the full B voice prefix.
original=stages.session
def session(path,*args,**kwargs):
    if path.name=='codec_decoder_cached.onnx':path=cb/path.name
    return original(path,*args,**kwargs)
stages.session=session
v=Voice(root,bb_threads=2,depth_threads=6,codec_threads=4,voice_b=True,codebooks=16)
real_decode=v.decode
cache={}
def decode(codes,offset,state):
    if k<16:
        x=np.full((len(codes),16),2048,dtype=np.int64);x[:,:k]=codes[:,:k];codes=x
    return real_decode(codes,offset,state)
v.decode=decode

def render(i,row):
    blocks=[];audio=[];parts=[];offset=0;begin=clock()
    for j,text in enumerate(row['segments']):
        codes=[]
        def emit(x):codes.append(x);v.queue.put(x)
        def replay():
            for x in cache[i,j]:emit(x)
            return {}
        if mode=='A':v.generate=replay
        if k==16:
            # Existing generator binds its queue method at creation; wrap decode instead.
            def tap(x,o,state):codes.extend(x);return decode(x,o,state)
            v.decode=tap
        else:v.decode=decode
        for x in v.speak(text,early=True):
            if not len(x):continue
            blocks.append([round((clock()-begin)*1000,2),len(x),offset]);offset+=len(x);audio.append(x)
        if k==16:cache[i,j]=np.stack(codes)
        parts.append(dict(v.stats,codec_ms=v.codec_ms))
    done=round((clock()-begin)*1000,2);x=np.concatenate(audio)
    assert np.isfinite(x).all() and np.max(abs(x))>0
    sha=hashlib.sha256(x.tobytes()).hexdigest()
    if k==16 and i<len(refs):assert sha==refs[i]['sha256'],(i,sha,refs[i]['sha256'])
    path=save/f'{i:02}-{mode}{k}.wav'
    with wave.open(str(path),'wb') as f:
        f.setparams((1,2,24000,0,'NONE','NONE'));f.writeframes((np.clip(x,-1,1)*32767).astype('<i2').tobytes())
    return dict(idx=i,experiment=mode,k=k,segments=row['segments'],parts=parts,done=done,sha=sha,blocks=blocks,peak=float(np.max(abs(x))),**measure(blocks,done))

for mode,k in [('B',16),('A',12),('A',8),('A',6),('A',4),('B',8),('B',12),('B',6)]:
    if mode=='B' and k<16:
        os.environ['M5_DEPTH']=str(cb/str(k))
        v.generate=stages.language(root/'depth_fused_nohead',v.data,6,emit=v.queue.put,bb_threads=2)
    with (dest/f'{mode}{k}.jsonl').open('x') as out:
        for i,row in enumerate(rows[:int(sys.argv[1])+1]):
            try:r=render(i,row)
            except RuntimeError as exc:
                if 'No EOS' not in str(exc) or k==16:raise
                r=dict(idx=i,experiment=mode,k=k,segments=row['segments'],error=str(exc))
            print(json.dumps(r,ensure_ascii=False),file=out,flush=True)
            print(mode,k,i,r.get('audio_ms'),r.get('done'),r.get('error',''))
