"""Client-side mapping; inject the consumer's real AudioChunk constructor."""
from contextlib import aclosing
import numpy as np


async def audio_chunks(frames, chunk_type):
    sequence = 0
    async with aclosing(frames):
        async for frame in frames:
            if (frame.sequence != sequence or frame.sample_rate != 24000 or
                    frame.is_final != (not frame.data) or len(frame.data) % 2):
                raise ValueError('Invalid utterance stream')
            samples = np.frombuffer(frame.data, dtype='<i2').astype(np.float32) / 32768.0
            yield chunk_type(samples, frame.sample_rate, sequence, frame.is_final)
            if frame.is_final:
                return
            sequence += 1
    raise EOFError('Utterance ended without final frame')


class SpeechBackend:
    """Face OS TTS interface over an utterance source with PCM frames."""
    def __init__(self, source, chunk_type):
        self._source = source
        self._chunk_type = chunk_type

    def synthesize_utterance(self, texts):
        return audio_chunks(self._source.synthesize_utterance(texts), self._chunk_type)

    def synthesize(self, text):
        async def single():
            yield text
        return self.synthesize_utterance(single())

    async def close(self):
        await self._source.close()
