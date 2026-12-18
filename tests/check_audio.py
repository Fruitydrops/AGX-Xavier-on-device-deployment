"""Run with the peer contract sources on PYTHONPATH. No NPU or audio device."""
import asyncio
from contextlib import aclosing
import numpy as np
from face_os.contracts.audio import AudioChunk
from face_os.motion.speech.robotalker.robotalker_audio import pcm_windows, ArrivalClock
from RoboTalker.stream_protocol import WindowPlan
from face_os.hardware.audio.audio_resample import resample_mono
from ff_engine.longcat import LongCat
from ff_engine.audio import SpeechBackend


async def phrases(*items):
    for item in items:
        yield item


async def main():
    tts = LongCat()
    backend = SpeechBackend(tts, AudioChunk)
    try:
        # An abandoned segment must never be delivered as the next reply.
        async with aclosing(tts.synthesize_utterance(phrases('准备好了。'))) as stream:
            await anext(stream)
        proc = tts._proc
        async with aclosing(tts.synthesize_utterance(phrases('这句话应该被打断，不应该进入下一轮。'))) as stream:
            task = asyncio.create_task(anext(stream))
            await asyncio.sleep(.05)
            task.cancel()
            assert isinstance((await asyncio.gather(task, return_exceptions=True))[0], asyncio.CancelledError)
        for texts in [('你好，很高兴见到你。', '今天过得怎么样？'), ('谢谢。',)]:
            received = []
            async def source():
                stream = (backend.synthesize(texts[0]) if len(texts)==1 else
                          backend.synthesize_utterance(phrases(*texts)))
                async with aclosing(stream) as chunks:
                    async for chunk in chunks:
                        received.append(chunk)
                        yield chunk
            plan = WindowPlan(start=42, initial_overlap=12, middle=60)
            clock = ArrivalClock()
            windows = [w async for w in pcm_windows(source(), plan, clock)]
            assert clock.finished and received[-1].is_final and len(received)==len(texts)+1
            assert proc is tts._proc and proc.returncode is None
            original = np.concatenate([c.samples for c in received])
            # The first window keeps 0.4 seconds of right context.
            committed = np.concatenate([windows[0][:16000], *windows[1:]]) if len(original)>=33600 else windows[0]
            np.testing.assert_allclose(committed, resample_mono(original, 24000, 16000), atol=1e-6)
            print('frames', [len(c.samples) for c in received], 'windows',list(map(len,windows)), 'committed',len(committed))
    finally:
        await backend.close()


if __name__=='__main__':
    asyncio.run(main())
