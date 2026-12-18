import os,sys,time,json,struct,subprocess,urllib.request,threading,hashlib
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import signal
import matched
from windows import measure
from sentence_chunker import SentenceChunker
longcat=os.getenv('FF_LONGCAT_PIPE')=='1'
steps=int(os.getenv('FF_ZIP_STEPS','4'))
assert steps in (0,4,8)
codebooks=None
if not steps and not longcat:
    from voice import active_codebooks
    codebooks=active_codebooks()
clock=time.monotonic
system=Path('../../llm/qwen3-4b/robot_zh.txt').read_text().strip()
key=Path(os.environ['AGX_KEY_FILE']).read_text().strip()
def post(path,**body):
    req=urllib.request.Request('http://127.0.0.1:8181/'+path,json.dumps(body).encode(),{'Content-Type':'application/json','Authorization':'Bearer '+key})
    return urllib.request.urlopen(req,timeout=90)
def messages(q):return [dict(role='system',content=system),*history[-6:],dict(role='user',content=q)]
def prime():
    start=clock();marker='FF_NEXT_USER_PLACEHOLDER_963'
    with post('apply-template',messages=messages(marker),chat_template_kwargs={'enable_thinking':False}) as resp:prompt=json.load(resp)['prompt']
    assert prompt.count(marker)==1
    with post('completion',prompt=prompt.split(marker)[0],n_predict=1,temperature=0,cache_prompt=True) as resp:resp.read()
    return round(1000*(clock()-start),1)
class Cut(SentenceChunker):
    def _find_boundary(self):
        s=self._buffer
        if self._emitted or not minimum:return super()._find_boundary()
        if minimum==3:
            for i,ch in enumerate(s):
                if i>=5 and ch in '。！？!?；;～~…\n':return i+1
            if s.startswith(('如果','假如','若是','不是','除非','只要','即使','虽然','要是','倘若')):return None
        else:
            boundary=super()._find_boundary()
            if boundary:return boundary
        for i,ch in enumerate(s):
            if i>=minimum and (ch=='，' or (ch==',' and (minimum!=3 or not s[i-1].isdigit()))):return i+1

class SupplyCut(SentenceChunker):
    # Target enough voiced text to cross the 3s mark by packet two.
    voiced=0
    def _find_boundary(self):
        s=self._buffer
        if not self._emitted:
            target=5 if minimum==3 or early_tail else 13
        elif self._emitted==1 and self.voiced<14:
            target=max(5,14-self.voiced)
        elif early_tail and self.voiced<27:
            target=max(7,27-self.voiced)
        else:
            target=20
        n=0
        for i,ch in enumerate(s):
            n+=ch.isalnum()
            if n>=target and ch in '，。！？!?；;：～~…\n':
                self.voiced+=n
                return i+1
        if len(s)>=48:
            self.voiced+=sum(c.isalnum() for c in s[:48]);return 48

def send(text):
    worker.stdin.write((json.dumps(text)+'\n').encode());worker.stdin.flush()
vae_mode=os.getenv('FF_LC_VAE_MARKER')
early_packets={'pcm':(), 'late':(), 'second':(2,), 'both':(1,2), 'first':(1,), None:()}[vae_mode]

def receive(start, capture=None, ready=(), second_vae=None):
    if capture:pcm=bytearray()
    blocks=[];vae=[];n=0;h=hashlib.sha256()
    while True:
        size,=struct.unpack('<I',worker.stdout.read(4))
        if size==0xffffffff:
            assert vae_mode and len(vae)==len(blocks)
            vae.append(round(1000*(clock()-start),1))
            if len(vae)==2 and second_vae is not None:second_vae.set()
            if len(vae) in early_packets and len(vae)<=len(ready):ready[len(vae)-1].set()
            continue
        if not size:break
        if vae_mode:assert len(vae)==len(blocks)+1
        data=worker.stdout.read(size);assert len(data)==size and size%2==0
        blocks.append([round(1000*(clock()-start),1),size//2,n]);n+=size//2;h.update(data)
        if len(blocks)<=len(ready):ready[len(blocks)-1].set()
        if capture:pcm.extend(data)
    done=round(1000*(clock()-start),1)
    if capture:
        import wave
        with wave.open(str(capture),'wb') as wav:
            wav.setparams((1,2,24000,0,'NONE','NONE'));wav.writeframes(pcm)
    if vae_mode:assert len(vae)==len(blocks)
    meta=dict(vae_ms=vae,resume=vae_mode) if vae_mode else {}
    return dict(**meta,blocks=blocks,done=done,sha256=h.hexdigest(),**measure(blocks,done))

class YieldSlot:
    # Only the single-use benchmark child of run.sh. Never target a shared service.
    def __init__(self):
        self.pid=int(os.environ['BENCH_LLM_PID'])
        assert Path(f'/proc/{self.pid}/exe').resolve().name=='llama-server'
        assert Path(f'/proc/{self.pid}/environ').read_bytes().split(b'\0').count(('AGX_KEY_FILE='+os.environ['AGX_KEY_FILE']).encode())==1
        self.start=self.end=None
        self.timer=threading.Timer(delay/1000,self.resume)
    def pause(self):
        self.start=clock();os.kill(self.pid,signal.SIGSTOP);self.timer.start()
    def resume(self):
        if self.start and not self.end:
            os.kill(self.pid,signal.SIGCONT);self.end=clock()

def turn(i):
    r=matched.run(i);start=clock()-r['asr_ms']/1000
    assert r['input'] and r['asr_ms']>=0
    def ms():return round(1000*(clock()-start),1)
    slot=YieldSlot() if delay else None
    capture=Path(f'/dev/shm/lc-{stamp}-c{minimum}-{i:02}.wav') if longcat else None
    ready=[threading.Event(),threading.Event()] if supply else []
    yields=[]
    second_vae=threading.Event() if vae_mode=='late' else None
    result=pool.submit(receive,start,capture,ready,second_vae);segments=[];events=[];chunker=(SupplyCut if supply else Cut)(6,30,16)
    def emit(s):
        if any(c.isalnum() for c in s):
            if supply and len(segments)<2:
                gate=YieldSlot();gate.pause()
            elif slot and not segments:slot.pause()
            segments.append([ms(),s]);send(s)
            if supply and len(segments)<=2:
                if second_vae is not None and len(segments)==2:
                    if second_vae.wait(delay/1000):ready[1].wait(0.090)
                else:
                    ready[len(segments)-1].wait(delay/1000)
                gate.timer.cancel();gate.timer.join();gate.resume()
                yields.append(round((gate.end-gate.start)*1000,1))
    with post('v1/chat/completions',messages=messages(r['input']),stream=True,temperature=0,max_tokens=96,cache_prompt=True,chat_template_kwargs={'enable_thinking':False}) as resp:
        for line in resp:
            if not line.startswith(b'data:'):continue
            if line[5:].strip()==b'[DONE]':break
            obj=json.loads(line[5:]);choice=obj['choices'][0];d=choice['delta'];tok=d.get('content') or ''
            if choice.get('finish_reason'):r['finish']=choice['finish_reason']
            assert not d.get('reasoning_content') and not d.get('reasoning')
            if tok:
                events.append([ms(),tok])
                for part in chunker.push(tok):emit(part)
        else:raise RuntimeError('incomplete SSE')
    for part in chunker.finish():emit(part)
    assert segments
    send(None);answer=''.join(t for _,t in events);assert '<think>' not in answer
    history.extend([dict(role='user',content=r['input']),dict(role='assistant',content=answer)])
    r.update(events=events,segments=segments,answer=answer,llm_done=ms(),cut=minimum,depth=depth,codebooks=codebooks)
    if steps or longcat:
        del r['codebooks'],r['depth']
        r.update(tts='longcat2-q8' if longcat else 'zipvoice-distill',steps=2 if longcat else steps,reference='S')
        if longcat:r['half_decoder']=bool(os.getenv('FF_LC_HALF_DECODER'))
    r.update(result.result(timeout=120))
    r['llm_backend']='sm72-'+os.environ['FF_QWEN_BACKEND']
    if supply:r.update(supply=True,pauses=yields,cap_ms=delay,early_tail=early_tail)
    elif slot:
        slot.timer.join();r['yield_ms']=round((slot.end-slot.start)*1000,1)
    return r

stamp=sys.argv[3];depth=int(sys.argv[4]);count=int(sys.argv[5]);matched.threshold=int(sys.argv[6]);history=[]
worker=subprocess.Popen(['bash','../../pipeline/worker.sh','bc',str(depth)],stdin=subprocess.PIPE,stdout=subprocess.PIPE)
try:
    with ThreadPoolExecutor(1) as pool:
        print('prime',prime());send('你好，很高兴见到你。');send(None);receive(clock());matched.run(10)
        for policy in sys.argv[7:]:
            if policy in ('isolated','paced'):
                if steps or longcat:raise ValueError('Use m5 for M5 trace replay')
                src=Path('../../pipeline/results/20261217-192059-d6-w500-c0.jsonl')
                with src.with_name(f'{stamp}-cb{codebooks}-d{depth}-{policy}.jsonl').open('x') as f:
                    for row in list(map(json.loads,src.read_text().splitlines()))[:count]:
                        start=clock();result=pool.submit(receive,start)
                        def until(ts):
                            if policy=='paced':time.sleep(max(0,start+(ts-row['segments'][0][0])/1000-clock()))
                        sent=[]
                        for ts,text in row['segments']:
                            until(ts);sent.append(round(1000*(clock()-start),1));send(text)
                        until(row['llm_done'])
                        send(None);r=result.result(timeout=120)
                        r.update(idx=row['idx'],codebooks=codebooks,sent=sent,source=src.name,match=r['sha256']==row['sha256'])
                        print(json.dumps(r),file=f,flush=True);print(policy,row['idx'],r['first'],r['ttfw'],r['match'])
                continue
            early_tail=policy.startswith('tail:')
            supply=early_tail or policy.startswith('supply:')
            if supply:
                assert longcat
                policy=policy.split(':',1)[1]
            minimum=int(policy.split(':')[0]);delay=int(policy.split(':')[1]) if ':' in policy else 0
            assert 0<=delay<=1200 and (not supply or delay>0)
            history.clear()
            path=Path(f'../../pipeline/results/{stamp}-cb{codebooks}-d{depth}-w{matched.threshold}-c{minimum}-y{delay}.jsonl')
            if steps:path=path.with_name(f'{stamp}-zipS{steps}-w{matched.threshold}-c{minimum}.jsonl')
            if longcat:path=path.with_name(f'{stamp}-longcatS-w{matched.threshold}-c{minimum}.jsonl')
            with path.open('x') as f:
                for i in range(1,count+1):
                    pref=prime();r=turn(i);r.update(prime=pref)
                    print(json.dumps(r,ensure_ascii=False),file=f,flush=True)
                    print(i,minimum,r['input'],r['finish'],r['segments'][0],r['first'],r['ttfw'],r['debt'],r['done'])
finally:
    worker.terminate();worker.wait(timeout=10)
