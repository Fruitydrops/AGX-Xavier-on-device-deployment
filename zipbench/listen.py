from bench import session,istft,root,clock,np,json
import wave
enc=session('text_encoder',True);voc=session('vocos');dec=session('half')
out=root/'audio';out.mkdir(exist_ok=True)
for idx,segments in json.loads((root/'sentences.json').read_text()).items():
 for key in ('S','L'):
  with np.load(root/(key+'.npz')) as f:ref=f['features'];tokens=f['tokens']
  for steps in (4,8):
   start=clock();clips=[]
   for j,(s,ids) in enumerate(segments):
    text=enc.run(None,dict(tokens=np.array([ids],'int64'),prompt_tokens=tokens,prompt_features_len=np.array(len(ref),'int64'),speed=np.array(1.,'f')))[0].astype('e')
    x=np.random.default_rng(1234+j).standard_normal(text.shape).astype('f');speech=np.zeros_like(text);speech[0,:len(ref)]=ref
    ts=np.linspace(0,1,steps+1);ts=ts/(2-ts)
    for a,b in zip(ts,ts[1:]):
     v=dec.run(None,dict(t=np.array(a,'e'),x=x.astype('e'),text_condition=text,speech_condition=speech,guidance_scale=np.array(1.,'e')))[0]
     x+=v.astype('f')*(b-a)
    mag,u,v=voc.run(None,dict(mels=np.ascontiguousarray(x[:,len(ref):,:].transpose(0,2,1)/.1)))
    pcm=istft(mag,u,v);assert np.isfinite(pcm).all() and pcm.std()>.002
    if j:clips.append(np.zeros(3600))
    clips.append(pcm)
   y=np.concatenate(clips);name=f'{int(idx):02}-{key}{steps}'
   print(name,round(clock()-start,3),round(len(y)/24000,3),round(y.std(),4),round(abs(y).max(),3))
   with wave.open(str(out/(name+'.wav')),'wb') as w:
    w.setparams((1,2,24000,0,'NONE','NONE'));w.writeframes((np.clip(y,-1,1)*32767).astype('<i2').tobytes())
