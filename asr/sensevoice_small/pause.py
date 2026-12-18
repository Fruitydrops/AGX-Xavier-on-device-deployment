from pathlib import Path
import numpy as np
from endpoint import quiet
clips=[np.load(Path('../../models/asr/extra')/f'input{i}.npy') for i in range(12)]
for pause in [240,360,440,520,600,680,760]:
    counts=[]
    for limit in (300,400,520,720):
        early=0
        for i,j in [(0,5),(6,3),(7,9),(4,1)]:
            a,b=clips[i],clips[j];a=a[:np.flatnonzero(abs(a)>.01)[-1]+1];b=b[np.flatnonzero(abs(b)>.01)[0]:]
            x=np.r_[a,np.zeros(16*pause),b];sil=0;started=False
            for t in range(640,len(a)+16*pause+1,640):
                if quiet(x[t-640:t]):sil+=40
                else:started=True;sil=0
                if started and sil>=limit and t>=8000:early+=1;break
        counts.append(early)
    print(pause,counts)
