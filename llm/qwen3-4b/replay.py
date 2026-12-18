"""Text-only replay, run from llm/qwen3-4b/ against single-slot llama-server."""
import argparse, json, time, urllib.request, statistics, math
from pathlib import Path
from sentence_chunker import SentenceChunker

parser = argparse.ArgumentParser()
parser.add_argument('label')
parser.add_argument('--prime', action='store_true')
parser.add_argument('--port', type=int, default=8181)
args = parser.parse_args()
system = Path('robot_zh.txt').read_text().strip()
questions = json.loads(Path('questions.json').read_text())
assert len(questions) == 12
history = []

def run(text, limit=96):
    body = dict(messages=[dict(role='system',content=system),*history[-6:],dict(role='user',content=text)],
                stream=True,temperature=0,max_tokens=limit,cache_prompt=True,
                chat_template_kwargs={'enable_thinking':False})
    req = urllib.request.Request(f'http://127.0.0.1:{args.port}/v1/chat/completions',
        json.dumps(body).encode(), {'Content-Type':'application/json'})
    row = dict(question=text,answer='')
    chunker = SentenceChunker(6,30,16)
    start = time.perf_counter()
    def elapsed(): return round((time.perf_counter()-start)*1000,1)
    with urllib.request.urlopen(req, timeout=180) as response:
        for line in response:
            if not line.startswith(b'data:'): continue
            if line[5:].strip()==b'[DONE]': break
            data = json.loads(line[5:])
            if 'timings' in data: row['timings'] = data['timings']
            delta = data['choices'][0]['delta']
            token = delta.get('content') or ''
            if delta.get('reasoning_content') or delta.get('reasoning') or any(tag in row['answer'][-8:]+token for tag in ('<think>', '</think>')):
                raise RuntimeError('thinking enabled')
            if token.strip(): row.setdefault('ttft',elapsed())
            row['answer'] += token
            if chunker.push(token): row.setdefault('phrase',elapsed())
        else: raise RuntimeError('incomplete response')
    row['done'] = elapsed()
    if limit>1 and not row['answer'].strip(): raise RuntimeError('empty response')
    row.setdefault('phrase',row['done'])
    return row

run('Hello',8)
rows=[]
with open('results/'+args.label+'.jsonl','x') as out:
    for i,q in enumerate(questions):
        prime = run('嗯',1)['done'] if args.prime else 0
        r=run(q)
        r.update(index=i+1,prime_ms=prime)
        history.extend([dict(role='user',content=q),dict(role='assistant',content=r['answer'])])
        rows.append(r)
        print(json.dumps(r,ensure_ascii=False),file=out,flush=True)
for key in ('ttft','phrase','prime_ms'):
    v=sorted(r[key] for r in rows)
    print(args.label,key,'p50/p90 ms',statistics.median(v),v[math.ceil(.9*len(v))-1])
