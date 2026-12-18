import os, hashlib
import json,sys,time,statistics as st
from pathlib import Path
from voice import Voice
import numpy as np
clock=time.perf_counter
bb,depth,codec=map(int,sys.argv[1:4])
rows=[json.loads(l) for l in Path('speech-cpu.jsonl').read_text().splitlines()]
if len(sys.argv)>4:
    rows=rows[:1]+[{'segments':[q]} for q in ['你好呀，','你叫小明，','我最喜欢蓝色，','你好呀，今天过得怎么样？','你好小明，很高兴认识你！','我最喜欢蓝色，像天空一样清爽。']]
start=clock();v=Voice(Path('../../../models/m5'),bb_threads=bb,depth_threads=depth,voice_b=True,codec_threads=codec)
load=round(1000*(clock()-start)); print('init ms',load,flush=True)
name=f'results/m5-cb{v.codebooks}-'+os.getenv('M5_TAG','')+os.getenv('M5_GPU','')+''.join(sys.argv[1:])+'-'+time.strftime('%H%M%S')+'.jsonl'
with open(name,'x') as f:
 for i,r in enumerate(rows):
    parts=r['segments'];blocks=[];n=0;begin=clock();peak=0;cpu=time.process_time()
    timings=[];h=hashlib.sha256()
    for text in parts:
        for x in v.speak(text,early=True):
            if not len(x):continue
            blocks.append((round((clock()-begin)*1000,1),len(x),n));n+=len(x);peak=max(peak,float(np.max(np.abs(x))))
            h.update(x.tobytes())
        timings.append(dict(v.stats,codec_ms=v.codec_ms))
    done=round((clock()-begin)*1000,1);assert peak>0 and n>0
    result=dict(codebooks=v.codebooks,cpu_s=time.process_time()-cpu,stages=timings,sha256=h.hexdigest(),index=i,segments=parts,pcm=blocks[0][0],continuous=round(max(t-o/24 for t,k,o in blocks),1),audio=n/24,done=done,blocks=blocks,init_ms=load,peak=peak)
    print(json.dumps(result,ensure_ascii=False),file=f,flush=True); print(i,result['pcm'],result['continuous'],round(done/(n/24),3),n/24,flush=True)
