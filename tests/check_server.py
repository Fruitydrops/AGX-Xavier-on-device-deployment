"""Loopback acceptance with real recorded speech. No input or playback devices."""
import asyncio
import json
from pathlib import Path
import wave
import aiohttp
from ff_engine.server import key_path, MODEL

BASE='http://127.0.0.1:8765'
ASR='/v1/asr/stream'
TTS='/v1/tts/stream'
CHAT='/v1/chat/completions'


async def idle(client):
    for _ in range(100):
        async with client.get('/ready') as r:
            assert r.status==200
            if not (await r.json())['active']:
                return
        await asyncio.sleep(.02)
    raise AssertionError('Leaked request')


async def connect(client, route, rid):
    ws = await client.ws_connect(route,headers={'X-Request-ID':rid})
    msg = await ws.receive_json(timeout=5)
    assert msg['type']=='ready' and msg['id']==rid
    return ws


async def speak(client, rid, text):
    ws = await connect(client,TTS,rid)
    try:
        await ws.send_json(dict(type='append',text=text))
        await ws.send_json(dict(type='end'))
        audio = await ws.receive_bytes(timeout=15)
        assert len(audio)>8000 and len(audio)%2==0
        assert await ws.receive_json(timeout=5)=={'type':'done','packets':1}
        return len(audio)
    finally:
        await ws.close()


async def check(client):
    async with client.get('/health',headers={'Authorization':'Bearer invalid'}) as r:
        assert r.status==401
    async with client.get('/v1/capabilities') as r:
        assert (await r.json())['concurrency']=={'asr':1,'llm':1,'tts':1}
    await idle(client)
    prefix={'messages':[dict(role='system',content='早上好。'*180)]}
    prefill=asyncio.ensure_future(client.post('/v1/prefill',json=prefix))
    await asyncio.sleep(.05)
    async with client.post(CHAT,json=dict(messages=[dict(role='user',content='你好')],stream=True,max_tokens=2)) as normal:
        assert normal.status==200 and b'[DONE]' in await normal.read()
    async with await prefill as interrupted:
        assert interrupted.status==409 and (await interrupted.json())['error']['code']=='preempted'
    print('PASS prefill preemption')
    await idle(client)
    ws = await connect(client,ASR,'speech')
    with wave.open('models/asr/audio/01.wav','rb') as f:
        pcm = f.readframes(f.getnframes())+bytes(32000)
    for pos in range(0,len(pcm),1280):
        await ws.send_bytes(pcm[pos:pos+1280])
        await asyncio.sleep(.04)
        if pos>=128000:
            break
    event = await ws.receive_json(timeout=8)
    assert event['type']=='final' and '移动支付' in event['text'],event
    await ws.close()
    print('ASR automatic endpoint:',event['text'])
    await idle(client)
    ws = await connect(client,ASR,'flush')
    for pos in range(0,115200,12800):
        await ws.send_bytes(pcm[pos:pos+12800])
    await ws.send_json({'type':'end'})
    assert '移动支付' in (await ws.receive_json(timeout=10))['text']
    await ws.close()
    await idle(client)
    ws = await connect(client,TTS,'speech-out')
    try:
        await connect(client,TTS,'other')
        raise AssertionError('duplicate TTS accepted')
    except aiohttp.WSServerHandshakeError as exc:
        assert exc.status==409
    body = dict(model=MODEL,stream=True,messages=[dict(role='system',content=Path('llm/qwen3-4b/robot_zh.txt').read_text().strip()),dict(role='user',content=event['text'])])
    async with client.post(CHAT,json=body,headers={'X-Session-ID':'other'}) as r:
        assert r.status==409
    async with client.post(CHAT,json=body) as r:
        assert r.status==200,r.status
        text=''; parts=[]; buf=''; done=False
        async for line in r.content:
            if not line.startswith(b'data:'):continue
            if line[5:].strip()==b'[DONE]':
                done=True
                break
            token=json.loads(line[5:])['choices'][0]['delta'].get('content') or ''
            text+=token;buf+=token
            if len(buf.strip())>=5 and any(c in token for c in '。！？，'):
                parts.append(buf.strip()); buf=''
                await ws.send_json(dict(type='append',text=parts[-1]))
        assert done and text.strip() and '<think>' not in text
        if buf.strip():
            parts.append(buf.strip())
            await ws.send_json(dict(type='append',text=parts[-1]))
    await ws.send_json(dict(type='end'))
    lengths = [len(await ws.receive_bytes(timeout=15))//2 for _ in parts]
    assert await ws.receive_json(timeout=5)==dict(type='done',packets=len(parts))
    await ws.close()
    print('LLM → TTS:',text.strip(),lengths)
    await idle(client)
    ws = await connect(client,TTS,'interrupt')
    await ws.send_json(dict(type='append',text='这段音频正在生成，应该立即丢弃，不能送入下一轮。'))
    await asyncio.sleep(.08)
    async with client.post('/v1/requests/interrupt/cancel') as r:
        assert r.status==202
    assert (await ws.receive_json(timeout=2))['type']=='cancelled'
    await ws.close()
    await idle(client)
    n = await speak(client,'after','谢谢。')
    assert n==14336*2,n
    await idle(client)
    ws = await connect(client,TTS,'disconnect')
    await ws.close()
    await idle(client)
    ws = await connect(client,ASR,'malformed')
    await ws.send_bytes(b'x')
    assert (await ws.receive_json(timeout=2))['type']=='error'
    await ws.close()
    await idle(client)
    body['messages'][-1]['content']='请讲一个完整的长故事。'
    async with client.post(CHAT,json=body,headers={'X-Request-ID':'long'}) as r:
        assert r.status==200
        await r.content.readline()
        async with client.post(CHAT,json=body) as busy:
            assert busy.status==409
        async with client.post('/v1/requests/long/cancel') as cancel:
            assert cancel.status==202
    await idle(client)
    body['messages'][-1]['content']='请只说你好。'
    async with client.post(CHAT,json=body) as r:
        assert r.status==200 and b'[DONE]' in await r.read()
    await idle(client)
    print('PASS auth, admission, ASR end, SSE, TTS EOF, cancel, disconnect, bad frame, reuse')


async def main():
    async with aiohttp.ClientSession(BASE,headers={'Authorization':'Bearer '+key_path().read_text().strip()}) as client:
        await asyncio.wait_for(check(client),90)


if __name__=='__main__':
    asyncio.run(main())
