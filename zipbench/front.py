import sys,wave,json,numpy as np,torch,torchaudio
from pathlib import Path
from pypinyin import lazy_pinyin,Style
from pypinyin.contrib.tone_convert import to_initials,to_finals_tone3
p=Path(__file__).parent
v={l.split('\t')[0]:int(l.split('\t')[1]) for l in (p/'tokens.txt').read_text(encoding='utf8').splitlines()}
def ids(s):
 out=[]
 for a in lazy_pinyin(s.translate(str.maketrans('，。？、！',',.?,!')),style=Style.TONE3,tone_sandhi=True,neutral_tone_with_five=True):
  if a in ',.?!':out.append(a);continue
  b=to_initials(a,strict=False)
  if b:out.append(b+'0')
  out.append(to_finals_tone3(a,strict=False,neutral_tone_with_five=True))
 return [v[t] for t in out]
f=wave.open('robot-dev/models/tts/output/m5_cpu/paired-15rkxw4q/1-api.wav');x=np.frombuffer(f.readframes(f.getnframes()),'<i2').astype('f')/32768
mel=torchaudio.transforms.MelSpectrogram(sample_rate=24000,n_fft=1024,hop_length=256,n_mels=100,power=1)
for key,a,b,s in [('S',2.92,4.74,'还能聊天，讲故事，'),('L',2.92,6.27,'还能聊天，讲故事，查天气，设提醒。'),('A',.22,2.52,'这台机器人能听懂人话。')]:
 y=torchaudio.functional.resample(torch.from_numpy(x[int(16000*a):int(16000*b)]),16000,24000)
 with wave.open(str(p/(key+'.wav')),'wb') as w:
  w.setparams((1,2,24000,0,'NONE','NONE'));w.writeframes((y.numpy()*32767).astype('<i2').tobytes())
 y=y*(.1/y.square().mean().sqrt());m=mel(y).clamp(min=1e-7).log().T.numpy()*.1
 print(key,len(m),len(ids(s)));np.savez(p/(key+'.npz'),features=m,tokens=np.array([ids(s)],'int64'))
texts={str(r['idx']):r['ref'] for r in map(json.loads,open('M5-listening/transcripts.jsonl',encoding='utf8')) if r['key']=='B12' and r['idx'] in [4,6,7,8,9,10]}
(p/'sentences.json').write_text(json.dumps({i:[[t,ids(t)] for t in s.replace('。','。|').split('|') if t] for i,s in texts.items()}))
