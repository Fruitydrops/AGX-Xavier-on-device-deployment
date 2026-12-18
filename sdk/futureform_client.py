"""Face OS adapter. Only aiohttp, numpy and the host's contract classes required."""
import asyncio
from contextlib import aclosing, asynccontextmanager
import json
import secrets

import aiohttp
import numpy as np


class Busy(RuntimeError):
    pass


class _Backend:
    def __init__(self, engine):
        self.engine = engine
        self.requests = set()

    async def close(self):
        await asyncio.gather(*(self.engine.cancel(rid) for rid in tuple(self.requests)))

    @asynccontextmanager
    async def request(self):
        rid = secrets.token_hex(12)
        self.requests.add(rid)
        try:
            yield {'X-Request-ID':rid}
        finally:
            self.requests.discard(rid)

    async def exchange(self, route, source):
        async with self.request() as headers:
            try:
                ws = await self.engine.http.ws_connect('/v1/'+route+'/stream', headers=headers)
            except aiohttp.WSServerHandshakeError as exc:
                if exc.status == 409:
                    raise Busy(route) from exc
                raise
            async with ws:
                ready = await ws.receive_json(timeout=10)
                expected_rate = 16000 if route=='asr' else 24000
                if (ready.get('type')!='ready' or ready.get('rate')!=expected_rate
                        or ready.get('id')!=headers['X-Request-ID']):
                    raise RuntimeError('Bad stream handshake')

                async def upload():
                    async for item in source:
                        if route=='tts':
                            await ws.send_json({'type':'append','text':item})
                        else:
                            if item.sample_rate!=16000:
                                raise ValueError('ASR expects 16000 Hz mono')
                            samples = np.asarray(item.samples, dtype=np.float32)
                            if samples.ndim!=1 or not np.isfinite(samples).all():
                                raise ValueError('Invalid ASR samples')
                            data = np.clip(np.rint(samples*32768),-32768,32767).astype('<i2').tobytes()
                            for offset in range(0,len(data),12800):
                                await ws.send_bytes(data[offset:offset+12800])
                            if item.is_final:
                                break
                    await ws.send_json({'type':'end'})

                sender = asyncio.create_task(upload())
                receiver = None
                try:
                    while True:
                        receiver = asyncio.create_task(ws.receive(timeout=100))
                        if sender is not None:
                            done,_ = await asyncio.wait((sender,receiver), return_when=asyncio.FIRST_COMPLETED)
                            if sender in done:
                                sender.result()
                                sender = None
                        msg = await receiver
                        if msg.type==aiohttp.WSMsgType.BINARY and route=='tts':
                            yield msg.data
                            continue
                        if msg.type!=aiohttp.WSMsgType.TEXT:
                            raise EOFError('Stream lost before final')
                        event = msg.json()
                        if event['type']=='cancelled':
                            raise asyncio.CancelledError
                        if event['type']!=('done' if route=='tts' else 'final'):
                            raise RuntimeError(event.get('code','Unexpected event'))
                        yield event
                        return
                finally:
                    tasks = [t for t in (sender,receiver) if t is not None]
                    for task in tasks:
                        task.cancel()
                    await asyncio.gather(*tasks, return_exceptions=True)


class ASR(_Backend):
    async def transcribe(self, chunks):
        async with aclosing(self.exchange('asr',chunks)) as events:
            async for event in events:
                text = event['text']
        yield self.engine.asr_event(text, True, 'final')


class LLM(_Backend):
    async def prefill(self, history):
        body = {'messages':[dict(role=m.role,content=m.content) for m in history]}
        async with self.request() as headers, self.engine.http.post(
                '/v1/prefill',headers=headers,json=body) as r:
            if r.status==409:
                return False
            r.raise_for_status()
            return (await r.json())['state']=='primed'

    async def stream_reply(self, messages):
        body = dict(model='ff-qwen3-4b',stream=True,temperature=0,max_tokens=96,
                    messages=[dict(role=m.role,content=m.content) for m in messages])
        async with self.request() as headers, self.engine.http.post(
                '/v1/chat/completions',headers=headers,json=body) as r:
            if r.status==409:
                raise Busy('llm')
            r.raise_for_status()
            async for line in r.content:
                if not line.startswith(b'data:'):
                    continue
                if line[5:].strip()==b'[DONE]':
                    await r.read()
                    return
                choices = json.loads(line[5:])['choices']
                if choices:
                    token = choices[0]['delta'].get('content')
                    if token:
                        yield token
            raise EOFError('LLM stream lost before DONE')


class TTS(_Backend):
    def synthesize(self, text):
        async def single():
            yield text
        return self.synthesize_utterance(single())

    async def synthesize_utterance(self, texts):
        seq = 0
        async with aclosing(self.exchange('tts',texts)) as events:
            async for item in events:
                if isinstance(item,dict):
                    if not seq or item['packets']!=seq:
                        raise EOFError('PCM count mismatch')
                    break
                samples = np.frombuffer(item,'<i2').astype(np.float32)/32768.0
                yield self.engine.audio_chunk(samples,24000,seq,False)
                seq += 1
        yield self.engine.audio_chunk(np.empty(0,np.float32),24000,seq,True)


class RemoteOfflineEngine:
    def __init__(self, base_url, key, *, audio_chunk, asr_event):
        self.base_url, self.key = base_url.rstrip('/'), key
        self.audio_chunk, self.asr_event = audio_chunk, asr_event
        self.asr, self.llm, self.tts = ASR(self), LLM(self), TTS(self)
        self.http = None

    async def __aenter__(self):
        self.http = aiohttp.ClientSession(self.base_url, headers={
            'Authorization':'Bearer '+self.key, 'X-Session-ID':secrets.token_hex(12)})
        try:
            async with self.http.get('/ready') as r:
                r.raise_for_status()
        except BaseException:
            await self.http.close()
            raise
        return self

    async def cancel(self, rid):
        async with self.http.post('/v1/requests/'+rid+'/cancel') as r:
            if r.status!=404:
                r.raise_for_status()

    async def __aexit__(self, *exc):
        await self.http.close()
