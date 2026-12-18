import sys,struct,re
from pathlib import Path
wire=sys.stdout.buffer
sys.stdout=sys.stderr
from bench import session,istft,root,np,json
from pypinyin import lazy_pinyin,Style
from pypinyin.contrib.tone_convert import to_initials,to_finals_tone3
p=root
v={l.split('\t')[0]:int(l.split('\t')[1]) for l in (p/'tokens.txt').read_text(encoding='utf8').splitlines()}
def tokenize(s):
 out=[]
 for a in lazy_pinyin(s.translate(str.maketrans('，。？、！',',.?,!')),style=Style.TONE3,tone_sandhi=True,neutral_tone_with_five=True):
  if a in ',.?!':out.append(a);continue
  b=to_initials(a,strict=False)
  if b:out.append(b+'0')
  out.append(to_finals_tone3(a,strict=False,neutral_tone_with_five=True))
 return [v[t] for t in out]
def prepare(text):
    text=text.replace('100%', '百分之百').replace('100％','百分之百')
    text=re.sub('[0-9]',lambda m:'零一二三四五六七八九'[int(m[0])],text)
    text=re.sub(r'[^一-鿿，。？、！,.?!：；]', '', text).replace('：','，').replace('；','，')
    return [t for part in re.findall(r'[一-鿿]+|[，。？、！,.?!]',text) for t in tokenize(part)]

def synth(ids,j):
    text=enc.run(None,dict(tokens=np.array([ids],'int64'),prompt_tokens=tokens,prompt_features_len=np.array(len(ref),'int64'),speed=np.array(1.,'f')))[0].astype('e')
    x=np.random.default_rng(1234+j).standard_normal(text.shape).astype('f');speech=np.zeros_like(text);speech[0,:len(ref)]=ref
    ts=np.linspace(0,1,steps+1);ts=ts/(2-ts)
    for a,b in zip(ts,ts[1:]):
     v=dec.run(None,dict(t=np.array(a,'e'),x=x.astype('e'),text_condition=text,speech_condition=speech,guidance_scale=np.array(1.,'e')))[0]
     x+=v.astype('f')*(b-a)
    mag,u,v=voc.run(None,dict(mels=np.ascontiguousarray(x[:,len(ref):,:].transpose(0,2,1)/.1)))
    pcm=istft(mag,u,v);assert np.isfinite(pcm).all() and pcm.std()>.002
    return (np.clip(pcm,-1,1)*32767).astype('<i2').tobytes()

if __name__=='__main__':
    steps=int(sys.argv[1]);assert steps in (4,8)
    with np.load(root/'S.npz') as f:ref=f['features'];tokens=f['tokens']
    enc=session('text_encoder',True);voc=session('vocos');dec=session('half')
    j=0
    for line in sys.stdin:
        s=json.loads(line)
        if s is None:
            j=0;data=b''
        else:
            ids=prepare(s);assert ids,s
            data=synth(ids,j);j+=1
        wire.write(struct.pack('<I',len(data))+data);wire.flush()
