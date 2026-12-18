import csv, json, sys, wave, resource, time
from pathlib import Path
import numpy as np, sherpa_onnx as sh
clock=time.perf_counter
root=Path('../../models/asr')
model,nt=sys.argv[1:3];n=int(nt)
refs=list(csv.DictReader(open('aishell10-endpoint.csv')))[:10]
start=clock()
if model=='para':
    rec=sh.OnlineRecognizer.from_paraformer(tokens=str(root/'tokens.txt'),encoder=str(root/'encoder.int8.onnx'),decoder=str(root/'decoder.int8.onnx'),num_threads=n)
elif model=='qwen':
    d=next(root.glob('sherpa-onnx-qwen3-asr-0.6B-int8*'))
    def file(k):return str(next(d.rglob(k+'*.onnx')))
    rec=sh.OfflineRecognizer.from_qwen3_asr(conv_frontend=file('conv_frontend'),encoder=file('encoder'),decoder=file('decoder'),tokenizer=str(next(d.rglob('vocab.json')).parent),num_threads=n,max_new_tokens=80)
elif model in ('sense','auto'):
    rec=sh.OfflineRecognizer.from_sense_voice(model=str(root/'sense/model.int8.onnx'),tokens=str(root/'sense/tokens.txt'),num_threads=n,language='zh' if model=='sense' else '',use_itn=False)
else:raise ValueError(model)
load=clock()-start
