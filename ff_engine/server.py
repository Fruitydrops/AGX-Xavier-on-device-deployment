"""Single-robot inference gateway. One active stream per model, no wait queue."""
import asyncio
from contextlib import aclosing
import hmac
import json
import logging
import os
from pathlib import Path
import re
import secrets
from aiohttp import web, WSMsgType, ClientError
from .longcat import LongCat
from .qwen import Qwen, MODEL
from .sense import SenseVoice

LOG = logging.getLogger('ff_engine')
ID = re.compile(r'[a-zA-Z0-9_.-]{1,64}')
CAPS = dict(model=MODEL, concurrency={'asr':1,'llm':1,'tts':1}, sessions=1,
            prefix_prefill=True, speculative_llm=False, speculative_tts=False, asr_partial=False,
            audio={'format':'pcm_s16le','channels':1,'input_hz':16000,'output_hz':24000})


def error(code, status=400):
    return web.json_response({'error':{'message':code,'code':code}},status=status)


async def single(text):
    yield text


class Gateway:
    def __init__(self, key):
        self.key = key
        self.active = {}
        self.tts = LongCat()
        self.qwen = Qwen()
        self.asr = None
        self.warm = False

    @property
    def ready(self):
        return self.warm and self.qwen.proc.returncode is None and self.tts.alive

    async def lifecycle(self, app):
        try:
            self.asr = SenseVoice()
            await self.asr.decode(bytes(32000))
            await self.qwen.start()
            async for _ in self.tts.synthesize_utterance(single('你好，很高兴见到你。')):
                pass
            self.warm = True
            LOG.info('ASR, Qwen and LongCat ready')
            monitor = asyncio.create_task(self.monitor())
            try:
                yield
            finally:
                monitor.cancel()
                await asyncio.gather(monitor, return_exceptions=True)
        finally:
            self.warm = False
            await self.tts.close()
            await self.qwen.close()
            if self.asr:
                self.asr.close()

    async def monitor(self):
        while self.warm:
            await asyncio.sleep(2)
            if self.warm and not self.ready:
                LOG.error('Inference worker lost; supervisor restart required')
                raise web.GracefulExit()

    async def shutdown(self, app):
        self.warm = False
        for _,_,task in list(self.active.values()):
            task.cancel()

    @web.middleware
    async def authorize(self, request, handler):
        if not hmac.compare_digest(request.headers.get('Authorization','').encode(),b'Bearer '+self.key):
            return error('unauthorized',401)
        return await handler(request)

    async def status(self, request):
        if request.path == '/v1/capabilities':
            return web.json_response(CAPS)
        return web.json_response(dict(ready=self.ready, active=sorted(self.active)),
            status=503 if request.path=='/ready' and not self.ready else 200)

    async def cancel(self, request):
        rid = request.match_info['id']
        for ident,session,task in self.active.values():
            if ident==rid and session==request.headers.get('X-Session-ID','robot'):
                task.cancel()
                return web.json_response({'id':rid,'state':'cancelling'},status=202)
        return error('not_active',404)

    async def submit(self, request):
        kind = request.match_info.route.name
        rid = request.headers.get('X-Request-ID',secrets.token_hex(12))
        session = request.headers.get('X-Session-ID','robot')
        if not ID.fullmatch(rid) or not ID.fullmatch(session):
            return error('invalid_id')
        if not self.ready:
            return error('not_ready',503)
        if kind in self.active or any(s!=session or i==rid for i,s,_ in self.active.values()):
            return error('busy',409)
        if kind=='prefill' and ('llm' in self.active or 'tts' in self.active):
            return error('busy',409)
        if kind in ('llm','tts') and 'prefill' in self.active:
            self.active['prefill'][2].cancel()
        task = asyncio.current_task()
        self.active[kind] = (rid,session,task)
        try:
            if kind in ('llm','prefill'):
                return await self.llm(request,rid,kind=='prefill')
            return await self.websocket(request,kind,rid)
        finally:
            self.active.pop(kind,None)

    async def llm(self, request, rid, prefill):
        try:
            body = await asyncio.wait_for(request.json(),5)
            messages = body['messages']
            limit = body.get('max_tokens',96)
            temp = body.get('temperature',0)
            if ((not prefill and body.get('stream') is not True) or body.get('model',MODEL)!=MODEL or
                not isinstance(messages,list) or not messages or len(messages)>64 or
                not all(isinstance(m,dict) and m.get('role') in ('user','assistant','system')
                        and isinstance(m.get('content'),str) for m in messages) or
                type(limit) is not int or not 1<=limit<=512 or
                type(temp) not in (float,int) or not 0<=temp<=2):
                return error('invalid_chat_request')
        except (KeyError,ValueError,TypeError,asyncio.TimeoutError):
            return error('invalid_chat_request')
        if prefill:
            if messages[-1]['role'] not in ('system','assistant'):
                return error('history_must_end_before_next_user')
            try:
                timings = await asyncio.wait_for(self.qwen.prefill(messages),15)
                return web.json_response(dict(id=rid,state='primed',**timings))
            except asyncio.CancelledError:
                return error('preempted',409)
            except (ClientError,ValueError,asyncio.TimeoutError):
                return error('prefill_failed',502)
        out = web.StreamResponse(headers={'Content-Type':'text/event-stream',
            'Cache-Control':'no-cache','X-Request-ID':rid})
        try:
            async with self.qwen.chat(messages,limit,temp) as upstream:
                if upstream.status!=200:
                    return error('chat_rejected',upstream.status)
                await out.prepare(request)
                async for chunk in upstream.content.iter_any():
                    await asyncio.wait_for(out.write(chunk),5)
                await out.write_eof()
                return out
        except ConnectionResetError:
            # Clients may disconnect as soon as the SSE [DONE] event arrives.
            if request.transport is None or request.transport.is_closing():
                raise asyncio.CancelledError
            raise
        except (ClientError,asyncio.TimeoutError):
            if not out.prepared:
                return error('llm_unavailable',502)
            raise

    async def websocket(self, request, kind, rid):
        ws = web.WebSocketResponse(max_msg_size=65536,heartbeat=20,compress=False)
        await ws.prepare(request)
        await ws.send_json(dict(type='ready',id=rid,rate=16000 if kind=='asr' else 24000))
        queue = asyncio.Queue(maxsize=64 if kind=='asr' else 2)

        async def read():
            ended = False
            async for msg in ws:
                if msg.type==WSMsgType.BINARY and kind=='asr' and not ended:
                    item = msg.data
                elif msg.type==WSMsgType.TEXT:
                    obj = json.loads(msg.data)
                    if not isinstance(obj,dict):
                        raise ValueError('invalid_message')
                    op = obj.get('type')
                    if op=='cancel':
                        return
                    if ended:
                        raise ValueError('input_closed')
                    if op=='end':
                        item = None
                        ended = True
                    elif kind=='tts' and op=='append':
                        item = obj.get('text')
                        if not isinstance(item,str) or not item.strip() or len(item)>256:
                            raise ValueError('invalid_phrase')
                    else:
                        raise ValueError('invalid_message')
                else:
                    raise ValueError('invalid_message')
                await asyncio.wait_for(queue.put(item),5)

        async def inputs():
            while True:
                item = await asyncio.wait_for(queue.get(),30)
                if item is None:
                    return
                yield item

        async def produce():
            if kind=='asr':
                text = await self.asr.transcribe(inputs())
                await ws.send_json(dict(type='final',text=text))
                return
            frames = self.tts.synthesize_utterance(inputs(), gate=self.qwen.yield_gpu)
            async with aclosing(frames):
                async for frame in frames:
                    if frame.is_final:
                        await ws.send_json(dict(type='done',packets=frame.sequence))
                    else:
                        await asyncio.wait_for(ws.send_bytes(frame.data),5)

        reader = asyncio.create_task(read())
        writer = asyncio.create_task(produce())
        terminal = None
        try:
            done,_ = await asyncio.wait([reader,writer],timeout=180,return_when=asyncio.FIRST_COMPLETED)
            if not done:
                raise asyncio.TimeoutError
            for task in done:
                task.result()
            if writer not in done:
                terminal = {'type':'cancelled'}
        except asyncio.CancelledError:
            terminal = {'type':'cancelled'}
        except (ValueError,asyncio.TimeoutError) as exc:
            terminal = {'type':'error','code':'invalid_input' if isinstance(exc,ValueError) else 'timeout'}
        except Exception:
            LOG.exception('worker failed: %s',rid)
            terminal = {'type':'error','code':'worker_failed'}
        finally:
            reader.cancel()
            writer.cancel()
            await asyncio.gather(reader,writer,return_exceptions=True)
        if terminal and not ws.closed:
            await ws.send_json(terminal)
        await ws.close()
        return ws

    def app(self):
        app = web.Application(middlewares=[self.authorize],client_max_size=65536)
        app.cleanup_ctx.append(self.lifecycle)
        app.on_shutdown.append(self.shutdown)
        for path in ('/health','/ready','/v1/capabilities'):
            app.router.add_get(path,self.status)
        app.router.add_post('/v1/prefill',self.submit,name='prefill')
        app.router.add_post('/v1/chat/completions',self.submit,name='llm')
        app.router.add_get('/v1/asr/stream',self.submit,name='asr',allow_head=False)
        app.router.add_get('/v1/tts/stream',self.submit,name='tts',allow_head=False)
        app.router.add_post('/v1/requests/{id}/cancel',self.cancel)
        return app


def key_path():
    return Path(os.getenv('FF_KEY_FILE',Path.home()/'.config/futureform/runtime.key'))


if __name__=='__main__':
    logging.basicConfig(level=logging.INFO)
    key = key_path()
    if not key.exists():
        key.parent.mkdir(mode=0o700,parents=True,exist_ok=True)
        with os.fdopen(os.open(key,os.O_WRONLY|os.O_CREAT|os.O_EXCL,0o600),'w') as f:
            f.write(secrets.token_hex(32)+'\n')
    secret = key.read_bytes().strip()
    if len(secret)<32:
        raise SystemExit('Invalid FF_KEY_FILE')
    web.run_app(Gateway(secret).app(),host=os.getenv('FF_BIND','127.0.0.1'),
                port=int(os.getenv('FF_PORT','8765')),handler_cancellation=True,access_log=None)
