"""Build an offline playlist after copying the measured WAVs and transcripts."""
import hashlib
import json
import statistics
import wave
from pathlib import Path

import numpy as np

root = Path(__file__).resolve().parent
data = [json.loads(s) for s in (root / 'transcripts.jsonl').read_text(encoding='utf-8').splitlines()]
clips = {}
hashes = []
for r in data:
    name = f"audio/{r['idx']:02}-{r['key']}.wav"
    p = root / name
    hashes.append(f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {name}")
    with wave.open(str(p)) as f:
        assert f.getparams()[:3] == (1, 2, 24000)
        pcm = f.readframes(f.getnframes())
        assert len(pcm) == 48 * r['audio_ms']
        clips[r['idx'], r['key']] = pcm
assert len(clips) == len(data)
assert all((i, 'B16') in clips for i in range(1, 11))
(root / 'audio.sha256').write_text('\n'.join(sorted(hashes)) + '\n', encoding='ascii')
(root / 'samples.js').write_text('const samples=' + json.dumps(data) + ';\n', encoding='ascii')

for key in ('A12', 'A8', 'A6', 'A4', 'B12', 'B8', 'B6'):
    ratios, snrs = [], []
    for i in range(1, 11):
        if (i, key) not in clips:
            continue
        x, y = [np.frombuffer(clips[i, k], '<i2').astype('f8') for k in ('B16', key)]
        ratios.append(len(y) / len(x))
        if key.startswith('A'):
            assert x.shape == y.shape
            snrs.append(10 * np.log10(np.sum(x*x) / np.sum((x-y)**2)))
    if ratios:
        print(key, 'n', len(ratios), 'duration ratio min/median/max',
              *(round(x, 3) for x in (min(ratios), statistics.median(ratios), max(ratios))),
              'aligned SNR dB', round(statistics.median(snrs), 2) if snrs else '-')

for mode in ('A', 'B'):
    sequence = [(i, k) for i in (6, 7, 9) if (i, mode+'8') in clips for k in ('B16', mode+'8')]
    if not sequence:
        continue
    with wave.open(str(root / f'{mode}-16-vs-8.wav'), 'wb') as f:
        f.setparams((1, 2, 24000, 0, 'NONE', 'NONE'))
        for i, key in sequence:
            f.writeframes(clips[i, key])
            f.writeframes(bytes(24000 if key == 'B16' else 48000))
    print(mode, sequence)
