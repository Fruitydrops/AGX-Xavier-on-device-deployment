import json,sys,wave,math,statistics,re
from pathlib import Path
import numpy as np
def load(p):
    with wave.open(str(p)) as f:return np.frombuffer(f.readframes(f.getnframes()),'<i2').astype(float)
a,b=map(Path,sys.argv[1:3]);v=[]
for i in range(2,8):
    x,y=[load(p/f'line_{i}.wav') for p in [a,b]];assert len(x)==len(y)
    print(i,'corr',round(np.corrcoef(x,y)[0,1],5),'snr',round(10*np.log10(np.sum(x*x)/max(np.sum((x-y)**2),1)),1),'clip',np.sum(abs(y)>=32766))
for name in sys.argv[3:]:
    s=Path(name).read_text();m=re.findall(r'\] wav_vae.decode_ms ([0-9.]+)',s);print(name,len(m),statistics.median(float(m[i]) for i in range(1,12) if i!=6))
