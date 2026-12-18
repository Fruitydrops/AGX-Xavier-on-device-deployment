"""Score a warmed, single-session LongCat run with an offline independent ASR."""
import csv,hashlib,json,math,re,statistics as st,sys,wave
from pathlib import Path
import numpy as np
import sherpa_onnx as sh
root=Path('../../models/asr/sense')
rec=sh.OfflineRecognizer.from_sense_voice(model=str(root/'model.int8.onnx'),tokens=str(root/'tokens.txt'),num_threads=4,language='zh',use_itn=False)
def clean(s):return re.sub(r'\W','',s.lower())
def distance(a,b):
    v=list(range(len(b)+1))
    for i,x in enumerate(a):
        u=[i+1]
        for j,y in enumerate(b):u.append(min(u[-1]+1,v[j+1]+1,v[j]+(x!=y)))
        v=u
    return v[-1]
