"""16 kHz mono PCM16LE input, offline CPU recognizer with early draft reuse."""
import asyncio
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
import sherpa_onnx
from asr.sensevoice_small.endpoint import quiet

MODEL = Path(__file__).resolve().parents[1] / 'models/asr/sense'
FRAME = 640 * 2  # 40 ms


class SenseVoice:
    def __init__(self):
        self.pool = ThreadPoolExecutor(1, thread_name_prefix='sense')
        self.rec = sherpa_onnx.OfflineRecognizer.from_sense_voice(
            model=str(MODEL/'model.int8.onnx'), tokens=str(MODEL/'tokens.txt'),
            language='zh', num_threads=6, use_itn=False)

    def _decode(self, data):
        samples = np.frombuffer(data, '<i2').astype(np.float32) / 32768.0
        stream = self.rec.create_stream()
        stream.accept_waveform(16000, samples)
        self.rec.decode_stream(stream)
        return stream.result.text.strip()

    def decode(self, data):
        return asyncio.get_running_loop().run_in_executor(self.pool, self._decode, data)

    async def transcribe(self, chunks):
        data = bytearray()
        pos = silence = 0
        started = False
        draft = None
        try:
            async for block in chunks:
                if not block or len(block) % 2 or len(data)+len(block) > 32000*30:
                    raise ValueError('invalid_audio')
                data.extend(block)
                while pos+FRAME <= len(data):
                    x = np.frombuffer(data[pos:pos+FRAME], '<i2').astype(np.float32)/32768.0
                    pos += FRAME
                    if quiet(x):
                        silence += 40
                    else:
                        started, silence = True, 0
                        if draft is not None:
                            draft.cancel()
                            draft = None
                    if started and silence >= 120 and pos >= 16000 and draft is None:
                        draft = self.decode(bytes(data[:pos]))
                    if draft is not None and silence >= 500:
                        return await draft
            if draft is not None and pos == len(data):
                return await draft
            if not data or (not started and pos == len(data)):
                return ''
            return await self.decode(bytes(data))
        finally:
            if draft is not None:
                draft.cancel()

    def close(self):
        self.pool.shutdown(cancel_futures=True)
