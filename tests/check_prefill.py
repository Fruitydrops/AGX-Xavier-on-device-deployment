"""Counterbalanced loopback TTFT test with and without known-history prefill."""
from pathlib import Path
from time import perf_counter
from statistics import median
import asyncio
import sys
import json
import aiohttp
from ff_engine.server import key_path,MODEL


async def main():
    rolling = "--rolling" in sys.argv
    system=Path('llm/qwen3-4b/robot_zh.txt').read_text().strip()
    test=Path('pipeline/results/20261218-184949-longcatS-w500-c3.jsonl')
    rows=list(map(json.loads,test.read_text().splitlines()))
    records=[]
    async with aiohttp.ClientSession('http://127.0.0.1:8765',headers={
            'Authorization':'Bearer '+key_path().read_text().strip()}) as http:
        async def prime(history):
            t=perf_counter()
            async with http.post('/v1/prefill',json={'messages':history}) as r:
                assert r.status==200,await r.text()
                data=await r.json()
                return round((perf_counter()-t)*1000,1),data

        async def reply(history,text):
            t=perf_counter();first=None;result='';completed=False;stats={}
            async with http.post('/v1/chat/completions',json=dict(model=MODEL,stream=True,
                    messages=[*history,dict(role='user',content=text)],temperature=0,max_tokens=12)) as r:
                assert r.status==200,await r.text()
                async for line in r.content:
                    if not line.startswith(b'data:'):continue
                    if line[5:].strip()==b'[DONE]':completed=True;break
                    data=json.loads(line[5:]);token=data['choices'][0]['delta'].get('content')
                    if 'timings' in data:stats=data['timings']
                    if token and token.strip() and first is None:first=round(1000*(perf_counter()-t),1)
                    result+=token or ''
            assert first and completed
            return first,result,stats.get('prompt_n'),stats.get('cache_n')

        if '--growing' in sys.argv:
            # Reply for the preceding turn comes directly from the live slot.
            # Keep every message and append the new user, without eviction.
            for i in range(1,6):
                history=[dict(role='system',content=system)]
                for old in rows[:i-1]:
                    history.extend([dict(role='user',content=old['input']),dict(role='assistant',content=old['answer'])])
                results={}
                for mode in (['plain','primed'] if i%2 else ['primed','plain']):
                    await reply(history[:1],'重置测试：只回复好。')
                    previous=await reply(history,rows[i-1]['input'])
                    prefix=[*history,dict(role='user',content=rows[i-1]['input']),dict(role='assistant',content=previous[1])]
                    if mode=='primed':cost,_=await prime(prefix)
                    results[mode]=await reply(prefix,rows[i]['input'])
                    results[mode+'_history']=prefix
                assert results['plain_history']==results['primed_history']
                a,b=results['plain'],results['primed']
                row=dict(idx=i+1,plain=a[0],primed=b[0],prep=cost,prompt_n=[a[2],b[2]],cache_n=[a[3],b[3]],same=a[1]==b[1])
                records.append(row);print(json.dumps(row))
            for k in ('plain','primed','prep'):print(k,median(r[k] for r in records))
            return
        for i in range(3,len(rows)):
            history=[dict(role='system',content=system)]
            for row in rows[i-3:i]:
                history.extend([dict(role='user',content=row['input']),dict(role='assistant',content=row['answer'])])
            # The private single-slot server disables the cross-prompt RAM cache.
            results={}
            for mode in (['plain','primed'] if i%2 else ['primed','plain']):
                if rolling:
                    previous=[history[0]]
                    for old in rows[max(0,i-4):i-1]:
                        previous.extend([dict(role='user',content=old['input']),dict(role='assistant',content=old['answer'])])
                    await reply(previous,rows[i-1]['input'])
                else:
                    await reply(history[:1],'重置测试：只回复好。')
                if mode=='primed':cost,meta=await prime(history)
                results[mode]=await reply(history,rows[i]['input'])
            a,b=results['plain'],results['primed']
            if rolling and i>3:
                assert a[2]>1, 'Control reused a future prompt'
            row=dict(idx=i+1,plain=a[0],primed=b[0],prep=cost,prompt_n=[a[2],b[2]],
                     cache_n=[a[3],b[3]],same=a[1]==b[1], opening=[a[1],b[1]])
            records.append(row);print(json.dumps(row,ensure_ascii=False))
        await prime([dict(role='system',content='用户代号是红苹果。')])
        result=await reply([dict(role='system',content='用户代号是蓝鲸。只回答代号。')],'我的代号是什么？')
        assert '蓝鲸' in result[1] and '红苹果' not in result[1],result
        print('changed prefix OK',result)
        for k in ('plain','primed','prep'):print(k,median(r[k] for r in records))


if __name__=='__main__':
    asyncio.run(main())
