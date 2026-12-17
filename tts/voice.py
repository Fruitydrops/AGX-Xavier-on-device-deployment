"""One local turn: WAV/text -> streaming llama.cpp -> M5 F -> PCM16 WAV."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import json
import os
from pathlib import Path
from queue import Queue
import socket
import subprocess
import sys
import tempfile
import time
import urllib.request
import wave

import numpy as np

def active_codebooks():
    value = int(os.getenv("M5_CODEBOOKS", "12"))
    if value not in (12, 16):
        raise ValueError("M5_CODEBOOKS must be 12 or 16")
    return value


class Voice:
    def __init__(self, root, npu=False, *, wide=False, short_tiles=False,
                 bb_threads=2, depth_threads=2, voice_b=False, codec_threads=4, codebooks=None):
        if codebooks is None:
            codebooks = 16 if npu else active_codebooks()
        if codebooks not in (12, 16) or (npu and codebooks != 16):
            raise ValueError("Unsupported M5 codebook count for this backend")
        self.codebooks = codebooks
        variant = root / "cb12" if codebooks == 12 else None
        if variant and os.getenv("M5_DEPTH"):
            raise ValueError("M5_DEPTH experiments require M5_CODEBOOKS=16")
        sys.path.insert(0, str(root / "ondevice-deps"))
        from rk_stages import TEXT, codec, language
        from tokenizers import Tokenizer
        self.tokenizer = Tokenizer.from_file(str(root / "weights/tokenizer.json"))
        self.emb = np.load(root / "weights/text_embeddings.npy", mmap_mode="r")
        with np.load(root / ("voice-b.npz" if voice_b else "fixture.npz")) as f:
            self.transcript = str(f["transcript"]) if voice_b else "猪携带该疾病，然后通过蚊子传染给人类。"
            old = self.embed(TEXT)
            np.testing.assert_array_equal(old, f["hidden"][0, :len(old)])
            self.prompt = f["hidden"][0, len(old):]
            self.data = dict(prefix=f["prefix"], past=f["past"])
        self.queue = Queue()
        self.generate = language(root / "depth_fused_nohead", self.data, depth_threads,
                                 emit=self.queue.put, bb_threads=bb_threads, variant=variant)
        self.npu = npu
        if npu:
            from models.tts.experiments.rk_pipeline import SplitCodec
            path = root / ("split_wide" if wide else "split_final")
            self.decode = SplitCodec(path, 4, path/"tail960.rknn", 960, short_tiles)
            _, self.initial = self.decode(self.data["prefix"], 0, self.decode.zero)
        else:
            self.decode, self.initial = codec(root / "mix123", self.data, codec_threads, streaming=True, variant=variant)

    def close(self):
        if self.npu:
            self.decode.rk.release()

    def embed(self, text):
        if "<|" in text:
            raise ValueError("Reserved M5 token")
        prefix = ("<|caption_begin|><|caption_end|><|accent_begin|><|accent_end|>"
                  "<|speaker_start|>None<|speaker_end|><|lang_begin|>Chinese<|lang_end|>"
                  + self.transcript)
        return self.emb[self.tokenizer.encode(prefix + text).ids]

    def produce(self):
        try:
            if os.getenv("M5_PIN")=="1": os.sched_setaffinity(0,{0})
            self.stats = self.generate()
        finally:
            self.queue.put(None)

    def prepare(self, text):
        hidden = np.concatenate([self.embed(text), self.prompt])[None]
        self.data.update(hidden=hidden, positions=np.arange(hidden.shape[1])[None])

    def speak(self, text, *, plan=(2, 2, 2, 2, 4), early=False):
        self.prepare(text)
        self.codec_ms = 0.0
        if self.npu:
            from .tiles import stream
            yield from stream(self, early)
            return
        state, offset = self.initial, len(self.data["prefix"])
        buf, tail = [], np.empty(0, np.float32)
        block = 0
        with ThreadPoolExecutor(1) as pool:
            result = pool.submit(self.produce)
            while True:
                code = self.queue.get()
                if code is not None:
                    buf.append(code)
                    # Two more codes guarantee 160 ms beyond this tail, even at EOS.
                    if early and len(buf) == 2 and len(tail):
                        yield tail
                        tail = np.empty(0, np.float32)
                if buf and (code is None or len(buf) == plan[min(block, len(plan)-1)]):
                    block += 1
                    tick = time.perf_counter()
                    pcm, state = self.decode(np.stack(buf), offset, state)
                    self.codec_ms += (time.perf_counter()-tick)*1000
                    offset += len(buf)
                    buf.clear()
                    pcm = np.concatenate([tail, pcm])
                    tail = pcm[-2400:]
                    if not np.isfinite(pcm).all():
                        raise ValueError("Invalid PCM")
                    if len(pcm) > 2400:
                        yield pcm[:-2400]
                if code is None:
                    break
            result.result()


