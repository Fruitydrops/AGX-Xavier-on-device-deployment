import sys, json, struct
from pathlib import Path
import numpy as np
from voice import Voice

# Keep native M5 dependencies isolated from the ASR process.
out=sys.stdout.buffer
sys.stdout=sys.stderr
voice=Voice(Path(__file__).resolve().parents[3]/'models/m5',bb_threads=2,depth_threads=int(sys.argv[1]),voice_b=True,codec_threads=4)
for line in sys.stdin:
    text=json.loads(line)
    if text is None:
        out.write(struct.pack('<I',0));out.flush();continue
    count=0
    for x in voice.speak(text,early=True):
        if not len(x):continue
        if not np.isfinite(x).all():raise ValueError('invalid PCM')
        pcm=(np.clip(x,-1,1)*32767).astype('<i2').tobytes()
        out.write(struct.pack('<I',len(pcm))+pcm);out.flush();count+=len(x)
    if not count:raise ValueError('empty segment')
