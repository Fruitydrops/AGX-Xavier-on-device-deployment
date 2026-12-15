import json,statistics as s,sys
from pathlib import Path

def rows(path):return [json.loads(line) for line in Path(path).read_text().splitlines()][1:]
refs=rows('speech-cpu.jsonl')
print('source n pcm_p50 continuous_p50 rtf_total')
for f in ['speech-api.jsonl','speech-wide.jsonl','speech-cpu.jsonl',*sys.argv[1:]]:
 r=rows(f)
 if [x['segments'] for x in r]!=[x['segments'] for x in refs]:
  print('different inputs',f);continue
 print(f,len(r),*[round(s.median(x[k] for x in r),1) for k in ('pcm','continuous')],round(sum(x['done'] for x in r)/sum(x['audio'] for x in r),3))
