"""Owned single-slot Qwen process; private credential, loopback, decode gate."""
import asyncio
import os
from pathlib import Path
import secrets
import socket
import struct
import tempfile
import time
import aiohttp

ROOT = Path(__file__).resolve().parents[1]
MODEL = 'ff-qwen3-4b'


class Qwen:
    def __init__(self):
        self.proc = self.http = self.gate = None
        self.port = 18181

    async def start(self):
        key = secrets.token_hex(32)
        self.http = aiohttp.ClientSession(base_url=f'http://127.0.0.1:{self.port}',
            headers={'Authorization':'Bearer '+key}, timeout=aiohttp.ClientTimeout(total=120))
        self.gate, child = socket.socketpair(type=socket.SOCK_SEQPACKET)
        self.gate.setblocking(False)
        with child, tempfile.NamedTemporaryFile(mode='w') as f, (ROOT/'.cache/runtime-qwen.log').open('w') as log:
            f.write(key+'\n')
            f.flush()
            env = dict(os.environ, AGX_HOST='127.0.0.1', AGX_PORT=str(self.port),
                       AGX_KEY_FILE=f.name, FF_GATE_FD=str(child.fileno()))
            self.proc = await asyncio.create_subprocess_exec('bash', str(ROOT/'services/llm.sh'),
                pass_fds=(child.fileno(),), env=env, stdout=log, stderr=log)
            for _ in range(180):
                if self.proc.returncode is not None:
                    raise RuntimeError('Qwen startup failed; see .cache/runtime-qwen.log')
                try:
                    async with self.http.get('/health',timeout=2) as r:
                        if r.status == 200:
                            break
                except (aiohttp.ClientError, asyncio.TimeoutError):
                    pass
                await asyncio.sleep(.5)
            else:
                raise TimeoutError('Qwen did not become ready')
            async with self.chat([{'role':'user','content':'你好'}], 1, 0) as response:
                response.raise_for_status()
                await response.read()
            maps = Path(f'/proc/{self.proc.pid}/maps').read_text()
            if '/qwen-fast/libggml-cuda.so.0' not in maps:
                raise RuntimeError('Missing fast CUDA runtime')

    def chat(self, messages, limit, temperature):
        return self.http.post('/v1/chat/completions',json=dict(model=MODEL, messages=messages,
            stream=True, max_tokens=limit, temperature=temperature, cache_prompt=True,
            chat_template_kwargs={'enable_thinking':False}))

    async def prefill(self, history):
        # Render exactly the same template, stopping at the next user content.
        marker = 'ff_next_user_'+secrets.token_hex(16)
        messages = [*history,dict(role='user',content=marker)]
        async with self.http.post('/apply-template',json=dict(messages=messages,
                chat_template_kwargs={'enable_thinking':False})) as response:
            response.raise_for_status()
            prompt = (await response.json())['prompt']
        if prompt.count(marker)!=1:
            raise ValueError('Unexpected template')
        # b8500 samples once when evaluating the last prompt position. Discard
        # the sample; no assistant message or speculative reply is retained.
        async with self.http.post('/completion',json=dict(prompt=prompt.split(marker)[0],
                cache_prompt=True,n_predict=1,temperature=0)) as response:
            response.raise_for_status()
            data = await response.json()
            if data.get('truncated'):
                raise ValueError('Prefix truncated')
            timings = data['timings']
            return {k:timings.get(k) for k in ('cache_n','prompt_n','prompt_ms')}

    def yield_gpu(self, pause):
        deadline = time.monotonic_ns()//1000000+1100 if pause else 0
        self.gate.send(struct.pack('=q',deadline))

    async def close(self):
        if self.gate:
            self.gate.close()
        if self.http:
            await self.http.close()
        if self.proc and self.proc.returncode is None:
            self.proc.terminate()
            try:
                await asyncio.wait_for(self.proc.wait(),10)
            except asyncio.TimeoutError:
                self.proc.kill()
                await self.proc.wait()
