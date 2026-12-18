"""Compare warm end-of-speech delivery traces by matched question and policy."""
import csv
import json
import math
import re
import statistics
import sys
from pathlib import Path
from windows import measure

refs = list(csv.DictReader(Path('../asr/sensevoice_small/aishell10-endpoint.csv').read_text().splitlines()))[:10]

def stats(values):
    v = sorted(values)
    if not v:
        return '-'
    return f'{statistics.median(v):.1f}/{v[math.ceil(.9*len(v))-1]:.1f}'

def clean(text):
    return re.sub(r'\W', '', text).lower()

def load(name, path, cut):
    rows = {}
    for r in map(json.loads, Path(path).read_text().splitlines()):
        i = r['idx']
        if not i:
            continue
        assert r['cut'] == cut and r['limit'] == 500 and i not in rows
        ref = refs[i-1]
        if name == 'API':
            assert r['speech_end_sample'] == int(ref['speech_end_sample']) and r['wav'].endswith(f'{i:02}.wav')
            r['phrase'] = r['parts'][0][0]
        else:
            assert r['id'] == ref['id']
            if name=='LC':
                assert (r['tts'],r['reference'],r['steps'])==('longcat2-q8','S',2)
                assert len(r['blocks'])==len(r['segments'])
            elif name.startswith('Z'):
                assert (r['tts'],r['reference'],r['steps']) == ('zipvoice-distill','S',int(name[1:]))
                assert len(r['blocks']) == len(r['segments'])
            else:
                assert r.get('codebooks', 16) == int(name[1:])
            r['phrase'] = r['segments'][0][0]
        assert r['asr_ms'] >= 0 and not r.get('early_endpoint')
        r.update(measure(r['blocks'],r['done'],r.get('rate',24000)))
        r['synth']=round(r['ttfw']-r['phrase'],1)
        r['stable'] = r['ttfw'] + r['debt']
        r['exact'] = clean(r['input']) == clean(ref['reference'])
        for key in ('1','1.4','3','6'):
            r['T'+key] = r['marks'].get(key)
        rows[i] = r
    assert sorted(rows) == list(range(1,11))
    return rows

for cut in (0,3):
    groups = {'API':load('API',f'results/cloud-w500-c{cut}.jsonl',cut),
              'B16':load('B16',f'results/20261217-192059-d6-w500-c{cut}.jsonl',cut)}
    if len(sys.argv)>1:
        groups['B12']=load('B12',f'results/{sys.argv[1]}-cb12-d6-w500-c{cut}-y0.jsonl',cut)
    if len(sys.argv)>2:
        assert len(sys.argv) in (4,5)
        for steps,stamp in zip((4,8),sys.argv[2:]):
            groups[f'Z{steps}']=load(f'Z{steps}',f'results/{stamp}-zipS{steps}-w500-c{cut}.jsonl',cut)
    if len(sys.argv)==5:
        groups['LC']=load('LC',f'results/{sys.argv[4]}-longcatS-w500-c{cut}.jsonl',cut)
    print('cut',cut,'P50/P90 ms; paired only')
    for key in ('asr_ms','phrase','first','T1','T1.4','ttfw','T3','T6','synth','debt','done','stable','audio_ms'):
        ids=[i for i in range(1,11) if all(rows[i][key] is not None for rows in groups.values())]
        print(key,len(ids),*[name+':'+stats(rows[i][key] for i in ids) for name,rows in groups.items()])
    for name,rows in groups.items():
        print(name,'exact,burst,debt>0,stop',sum(r['exact'] for r in rows.values()),sum(r['mode']=='burst' for r in rows.values()),sum(r['debt']>0 for r in rows.values()),sum(r.get('finish')=='stop' for r in rows.values()) if name!='API' else 'n/a')
    if 'B12' in groups:
        a=groups['B12']; b=groups['B16']
        print('B12 all T6',stats(r['T6'] for r in a.values() if r['T6'] is not None),'same answers',sum(a[i]['answer']==b[i]['answer'] for i in a))
        print('B12 earlier TTFW',sum(a[i]['ttfw']<b[i]['ttfw'] for i in a))
        print('B12 all T3',stats(r['T3'] for r in a.values() if r['T3'] is not None))
    if 'Z8' in groups:
        print('same Z4/Z8 texts',sum(groups['Z4'][i]['segments'][0][1]==groups['Z8'][i]['segments'][0][1] for i in a),sum(groups['Z4'][i]['answer']==groups['Z8'][i]['answer'] for i in a))
        for name in ('Z4','Z8','LC'):
            if name not in groups:continue
            z=groups[name]
            print(name,'TTFW <=2s',sum(r['ttfw']<=2000 for r in z.values()),'stable <=2s',sum(r['stable']<=2000 for r in z.values()),'T6 all',stats(r['T6'] for r in z.values() if r['T6'] is not None),'first duration',stats(r['blocks'][0][1]/24 for r in z.values()))
