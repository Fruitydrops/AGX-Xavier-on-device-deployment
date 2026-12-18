"""Face OS contract replay against an already running gateway. No robot devices."""
import asyncio
from contextlib import aclosing
import json
from pathlib import Path
import sys
import wave
import numpy as np
from face_os.contracts.dialogue import ASREvent, AudioChunk, ChatMessage
from face_os.motion.speech.robotalker.robotalker_audio import pcm_windows, ArrivalClock
from RoboTalker.stream_protocol import WindowPlan
from sdk.futureform_client import RemoteOfflineEngine
from ff_engine.server import key_path
from face_os.cognition.dialogue.sentence_chunker import SentenceChunker
from face_os.cognition.speech_text import normalize_speech_text


async def recorded(i):
    with wave.open(f'models/asr/audio/{i:02}.wav','rb') as f:
        data = np.frombuffer(f.readframes(f.getnframes()),'<i2').astype(np.float32)/32768
    for seq,j in enumerate(range(0,len(data),640)):
        yield AudioChunk(data[j:j+640],16000,seq,j+640>=len(data))


async def main(count):
    system = ChatMessage('system',Path('llm/qwen3-4b/robot_zh.txt').read_text().strip())
    history=[]
    plan=WindowPlan(start=42,initial_overlap=12,middle=60)
    async with RemoteOfflineEngine('http://127.0.0.1:8765',key_path().read_text().strip(),
                                   audio_chunk=AudioChunk,asr_event=ASREvent) as engine:
        for turn in range(count):
            assert await engine.llm.prefill([system,*history[-6:]])
            events=[e async for e in engine.asr.transcribe(recorded(turn%10+1))]
            assert len(events)==1 and events[0].is_final and events[0].text
            history.append(ChatMessage('user',events[0].text))
            tokens=[]
            async def phrases():
                chunker=SentenceChunker(6,30,12)
                async with aclosing(engine.llm.stream_reply([system,*history[-7:]])) as stream:
                    async for token in stream:
                        tokens.append(token)
                        for part in chunker.push(token):
                            if text:=normalize_speech_text(part):
                                yield text
                for part in chunker.finish():
                    if text:=normalize_speech_text(part):
                        yield text
            clock=ArrivalClock()
            blocks=engine.tts.synthesize_utterance(phrases())
            windows=[len(w) async for w in pcm_windows(blocks,plan,clock)]
            assert clock.finished and windows and all(windows) and tokens
            history.append(ChatMessage('assistant',''.join(tokens)))
            print(json.dumps(dict(turn=turn+1,query=events[0].text,events=len(tokens),
                                  seconds=round(clock.received,3),windows=windows),ensure_ascii=False))


if __name__=='__main__':
    asyncio.run(main(int(sys.argv[1]) if len(sys.argv)>1 else 10))
