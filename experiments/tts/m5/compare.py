from report import rows,sys
ref=rows(sys.argv[1]);print('per frame ms: bb depth codec; PCM matches; code matches')
for path in sys.argv[1:]:
 if [x["segments"] for x in rows(path)] != [x["segments"] for x in ref]: continue
 r=rows(path);a=[s for x in r for s in x['stages']];n=sum(s['frames'] for s in a)
 print(path,*[round(sum(s[k] for s in a)*scale/n,2) for k,scale in [('backbone_s',1000),('depth_s',1000),('codec_ms',1)]],sum(x['sha256']==y['sha256'] for x,y in zip(r,ref)),sum(x['codes_sha256']==y['codes_sha256'] for x,y in zip(a,[s for z in ref for s in z['stages']])))
