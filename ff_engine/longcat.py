"""One resident, single-flight LongCat worker. No model load at import time."""
import asyncio
import json
import os
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import AsyncIterator

ROOT = Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class PCM:
    data: bytes
    sequence: int
    is_final: bool = False
    sample_rate: int = 24000


class LongCat:
    def __init__(self):
        self._proc = None
        self._busy = asyncio.Lock()
        self._closed = False
        self._pending = None

    @property
    def alive(self):
        return self._proc is not None and self._proc.returncode is None

    async def _stop(self):
        proc, self._proc = self._proc, None
        if proc is None:
            return
        if proc.returncode is None:
            proc.terminate()
        try:
            await asyncio.wait_for(proc.communicate(), 5)
        except asyncio.TimeoutError:
            proc.kill()
            await proc.communicate()

    async def _exchange(self, text):
        if self._closed:
            raise RuntimeError('LongCat closed')
        if self._proc is None:
            env = dict(os.environ, FF_LC_RUNTIME='longcat-q8y64', FF_LC_HALF_DECODER='1')
            env.pop('FF_LC_VAE_MARKER', None)
            self._proc = await asyncio.create_subprocess_exec(
                'bash', str(ROOT / 'tts/longcat/worker.sh'), env=env,
                stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE)
        proc = self._proc
        proc.stdin.write((json.dumps(text, ensure_ascii=False) + '\n').encode())
        await proc.stdin.drain()
        size, = struct.unpack('<I', await proc.stdout.readexactly(4))
        if size > 24000 * 2 * 60 or size % 2 or (size == 0) != (text is None):
            raise ValueError('Invalid PCM frame')
        return await proc.stdout.readexactly(size)

    async def _request(self, text):
        try:
            return await asyncio.wait_for(self._exchange(text), 90)
        except BaseException:
            await self._stop()
            raise

    async def _read(self, text):
        # Only one request in flight. Abandon its result, never its pipe reader.
        if self._pending is not None:
            previous = self._pending
            try:
                await asyncio.shield(previous)
            finally:
                if previous.done():
                    self._pending = None
        task = self._pending = asyncio.create_task(self._request(text))
        try:
            return await asyncio.shield(task)
        finally:
            if task.done() and not task.cancelled():
                task.exception()
                self._pending = None

    async def synthesize_utterance(self, texts: AsyncIterator[str], *, gate=None) -> AsyncIterator[PCM]:
        async with self._busy:
            sequence = 0
            async for text in texts:
                if not text.strip():
                    continue
                priority = gate is not None and sequence < 2
                if priority:
                    gate(True)
                try:
                    data = await self._read(text)
                finally:
                    if priority:
                        gate(False)
                yield PCM(data, sequence)
                sequence += 1
            if not sequence:
                raise ValueError('No speakable phrases')
            await self._read(None)
        yield PCM(b'', sequence, True)

    async def close(self):
        self._closed = True
        async with self._busy:
            if self._pending is not None:
                await asyncio.gather(self._pending, return_exceptions=True)
                self._pending = None
            await self._stop()
