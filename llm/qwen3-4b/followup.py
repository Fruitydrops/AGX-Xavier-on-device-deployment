"""Text-only replay, run from llm/qwen3-4b/ against single-slot llama-server."""
import re, argparse, json, time, urllib.request, statistics, math
from pathlib import Path
from sentence_chunker import SentenceChunker

parser = argparse.ArgumentParser()
parser.add_argument('label')
parser.add_argument('--strategy', choices=['normal','prime','prefix'], default='prefix')
parser.add_argument('--trace',action='store_true')
parser.add_argument('--quality',action='store_true')
parser.add_argument("--extra",action="store_true")
parser.add_argument('--port', type=int, default=8181)
args = parser.parse_args()
system = Path('robot_zh.txt').read_text().strip()
questions = json.loads(Path('questions.json').read_text())
assert len(questions) == 12
if args.quality:
    questions=json.loads(Path('quality.json').read_text())
if args.extra: questions += json.loads(Path("extra.json").read_text())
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
            if args.trace and token:
                t=elapsed()
                row.setdefault('events',[]).append([t,token])
                match=re.search(r'^.{4,14}?[，。！？!?；;：]',row['answer'])
                if match and 'early' not in row and 'phrase' not in row:
                    row.update(early=t,cut=match.group())
            if chunker.push(token): row.setdefault('phrase',elapsed())
        else: raise RuntimeError('incomplete response')
    row['done'] = elapsed()
    if limit>1 and not row['answer'].strip(): raise RuntimeError('empty response')
    row.setdefault('phrase',row['done'])
    if args.trace: row.setdefault('early',row['phrase'])
    return row

def prefix():
    start=time.perf_counter()
    def post(path,body):
        req=urllib.request.Request(f'http://127.0.0.1:{args.port}/'+path,json.dumps(body).encode(),{'Content-Type':'application/json'})
        with urllib.request.urlopen(req, timeout=90) as response: return json.load(response)
    marker='FF_NEXT_USER_PLACEHOLDER_963'
    messages=[dict(role='system',content=system),*history[-6:],dict(role='user',content=marker)]
    prompt=post('apply-template',dict(messages=messages,chat_template_kwargs={'enable_thinking':False}))['prompt']
    assert prompt.count(marker)==1
    post('completion',dict(prompt=prompt.split(marker)[0],n_predict=1,temperature=0,cache_prompt=True))
    return round((time.perf_counter()-start)*1000,1)

run('Hello',8)
rows=[]
with open('results/'+args.label+'.jsonl','x') as out:
    for i,q in enumerate(questions):
        if args.quality and i%3==0: history.clear()
        prime = prefix() if args.strategy=='prefix' else run('嗯',1)['done'] if args.strategy=='prime' else 0
        r=run(q)
        r.update(index=i+1,prime_ms=prime)
        history.extend([dict(role='user',content=q),dict(role='assistant',content=r['answer'])])
        rows.append(r)
        print(json.dumps(r,ensure_ascii=False),file=out,flush=True)
print('median cache/prompt',*[statistics.median(r['timings'][k] for r in rows) for k in ('cache_n','prompt_n')])
for key in ('ttft','phrase','prime_ms'):
    v=sorted(r[key] for r in rows)
    print(args.label,key,'p50/p90 ms',statistics.median(v),v[math.ceil(.9*len(v))-1])
