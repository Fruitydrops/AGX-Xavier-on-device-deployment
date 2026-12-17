import asyncio,json,time,statistics,math
from pathlib import Path
from LLMInteraction.application.sentence_chunker import SentenceChunker
from LLMInteraction.backends.llm.openai_compatible import OpenAICompatibleLLM
from LLMInteraction.backends.tts.dashscope import DashScopeTTS
from LLMInteraction.config.settings import load_dashscope_env,load_settings
from LLMInteraction.core.contracts import ChatMessage as M
from LLMInteraction.ondevice.wav_turn import WavTurns
class Cut(SentenceChunker):
 def _find_boundary(self):
    s=self._buffer
    if self._emitted:return super()._find_boundary()
    for i,ch in enumerate(s):
        if i>=5 and ch in '。！？!?；;～~…\n':return i+1
    if s.startswith(('如果','假如','若是','不是','除非','只要','即使','虽然','要是','倘若')):return None
    for i,ch in enumerate(s):
        if i>=3 and (ch=='，' or (ch==',' and not s[i-1].isdigit())):return i+1
async def main():
 load_dashscope_env();cfg=load_settings();cfg['asr']['turn_detection_silence_ms']=500
 cfg['llm'].update(temperature=0,thinking='off',max_output_tokens=96)
 prompt=Path('LLMInteraction/config/prompts/robot_zh.txt').read_text().strip()
 llm=OpenAICompatibleLLM(cfg['llm']);tts=DashScopeTTS(cfg['tts']);turns=WavTurns(cfg,False,500,llm,prompt,False)
 try:
    await llm.preload();await tts.preload();await turns.preload()
    for policy in [0,3]:
     hist=[];rows=[]
     with Path(__file__).with_name(f'cloud-w500-c{policy}.jsonl').open('x') as out:
      for i in range(11):
       r=dict(route='api',idx=i,cut=policy,limit=500,blocks=[],parts=[])
       ref,_=await asyncio.wait_for(turns.recognize(Path(f'live-sweep/aishell10/{i or 10:02}.wav'),r),45)
       def ms():return round(1000*(time.perf_counter()-ref),1)
       user=M('user',r['input'])
       async def phrases():
        c=(Cut if policy else SentenceChunker)(6,30,16)
        async for tok in llm.stream_reply([M('system',prompt),*hist[-6:],user]):
         if tok:
          r.setdefault('ttft',ms())
          for part in c.push(tok):
           if any(x.isalnum() for x in part):r['parts'].append([ms(),part]);yield part
        for part in c.finish():
         if any(x.isalnum() for x in part):r['parts'].append([ms(),part]);yield part
       n=0
       async for chunk in tts.synthesize_utterance(phrases()):
        t=ms();k=len(chunk.samples);rate=chunk.sample_rate
        if not k:continue
        assert rate==tts.sample_rate
        r['blocks'].append([t,k,n]);n+=k;r.setdefault('first',t)
        for x in [1,1.4,3,6]:
         if n>=round(rate*x):r.setdefault('T'+str(x),t)
       assert n;r.update(done=ms(),rate=rate,audio=n/rate)
       print(json.dumps(r,ensure_ascii=False),file=out,flush=True)
       if i and not r['early_endpoint']:
        rows.append(r);hist.extend([user,M('assistant',''.join(t for _,t in r['parts']))])
     for key in ['first','T1.4','T3','T6']:
      a=sorted(x[key] for x in rows if key in x);print('METRIC',policy,key,len(a),statistics.median(a) if a else None,a[math.ceil(.9*len(a))-1] if a else None,flush=True)
 finally:await turns.close();await llm.close();await tts.close()
asyncio.run(main())
