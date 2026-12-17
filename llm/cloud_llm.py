import asyncio,json,time
from pathlib import Path
from LLMInteraction.config.settings import load_dashscope_env,load_settings
from LLMInteraction.backends.llm.openai_compatible import OpenAICompatibleLLM
from LLMInteraction.core.contracts import ChatMessage as M
async def main():
 load_dashscope_env();cfg=load_settings()['llm'];llm=OpenAICompatibleLLM(dict(cfg,temperature=0,thinking='off'))
 assert llm.model=='qwen-flash' and llm.thinking_protocol=='dashscope'
 system=Path('LLMInteraction/config/prompts/robot_zh.txt').read_text().strip();hist=[]
 rows=list(map(json.loads,Path(__file__).with_name('local12.jsonl').read_text().splitlines()));assert len(rows)==12
 try:
  await llm.preload()
  for i,r in enumerate([dict(question='你好'),*rows]):
   q=r['question'];msgs=[M('system',system),*hist[-6:],M('user',q)];events=[];start=time.perf_counter()
   async for token in llm.stream_reply(msgs):events.append([round(1000*(time.perf_counter()-start),1),token])
   done=round(1000*(time.perf_counter()-start),1);ans=''.join(t for _,t in events);assert ans.strip() and '<think>' not in ans
   if i:
    print(json.dumps(dict(index=i,question=q,answer=ans,events=events,ttft=next(t for t,s in events if s.strip()),done=done),ensure_ascii=False),flush=True)
    hist.extend([M('user',q),M('assistant',r['answer'])])
 finally:await llm.close()
asyncio.run(main())
