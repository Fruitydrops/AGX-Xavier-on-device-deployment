"""Compare full worker output with PCM16 from the actual listening files."""
import hashlib
import json
import os
from pathlib import Path
import struct
import subprocess

here = Path(__file__).resolve().parent
expected = {key: digest for digest, key in (s.split() for s in (here / 'pcm16.sha256').read_text().splitlines())}
for k in (12, 16):
    env = dict(os.environ, FF_ZIP_STEPS='0')
    env.pop('M5_CODEBOOKS', None)
    if k == 16:
        env['M5_CODEBOOKS'] = '16'
    rows = [json.loads(line) for line in (here / 'results' / f'B{k}.jsonl').read_text().splitlines()][1:]
    assert len(rows) == 10
    with subprocess.Popen(['bash', 'worker.sh', 'bc', '6'], cwd=here.parents[1] / 'pipeline',
                          stdin=subprocess.PIPE, stdout=subprocess.PIPE, env=env) as p:
        try:
            for row in rows:
                key = f"{row['idx']:02}-B{k}"
                for text in [*row['segments'], None]:
                    p.stdin.write((json.dumps(text)+'\n').encode())
                p.stdin.flush()
                digest = hashlib.sha256()
                while True:
                    size, = struct.unpack('<I', p.stdout.read(4))
                    if size == 0:
                        break
                    digest.update(p.stdout.read(size))
                if digest.hexdigest() != expected[key]:
                    raise RuntimeError(f'PCM mismatch: {key}')
            print(f'B{k}: 10/10 identical PCM16', flush=True)
        finally:
            p.stdin.close()
            if p.wait(timeout=15):
                raise RuntimeError('Worker failed')
