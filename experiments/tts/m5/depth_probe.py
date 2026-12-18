import json,os,time,statistics,collections,hashlib
from pathlib import Path
import numpy as np,onnxruntime as ort
root=Path('../../../models/m5');rng=np.random.default_rng(1234)
feeds=[dict(hidden=rng.standard_normal((1,512)).astype('f'),noise=rng.exponential(size=(16,1,2051)).astype('f'),allow_eos=np.array([False])) for _ in range(24)]
base=os.sched_getaffinity(0)
reference=[]
def test(folder,gpu=False,pin=False,prof=False):
    opts=ort.SessionOptions(); opts.intra_op_num_threads=6; opts.inter_op_num_threads=1
    opts.add_session_config_entry('session.intra_op.allow_spinning','1')
    if pin:opts.add_session_config_entry('session.intra_op_thread_affinities','2;3;4;5;6')
    if prof:opts.enable_profiling=True;opts.profile_file_prefix='../../../.cache/m5depth'
    ep='CUDAExecutionProvider' if gpu else 'CPUExecutionProvider'
    s=ort.InferenceSession(str(root/folder/'depth_frame.onnx'),opts,providers=[ep]);assert s.get_providers()[0]==ep
    if pin:os.sched_setaffinity(0,{0})
    tokens=[]
    times=[];h=hashlib.sha256()
    for f in feeds[:4 if prof else 24]:
        t=time.perf_counter();out=s.run(None,f);times.append(round((time.perf_counter()-t)*1000,3));h.update(out[0].tobytes())
        assert all(np.isfinite(v).all() for v in out)
        tokens.extend(out[0].ravel().tolist())
    if folder=="weights" and gpu:reference[:]=tokens
    os.sched_setaffinity(0,base)
    if prof:
        p=Path(s.end_profiling());ops=collections.Counter()
        for e in json.loads(p.read_text()):
            if e['name'].endswith('_kernel_time'):ops[e['args']['op_name']]+=e['dur']
        p.unlink();print(json.dumps(dict(profile_us=ops)),flush=True);return
    print(json.dumps(dict(matches=sum(x==y for x,y in zip(reference,tokens)) if reference else None,total=len(tokens),folder=folder,ep=ep,pin=pin,median=statistics.median(times[4:]),times=times,hash=h.hexdigest())),flush=True)
q='depth_fused_nohead'
if __name__=='__main__':
    if os.getenv('FP16_PROBE'):
        for folder in (q,'weights','raw16','packed16',q):test(folder,folder!=q)
    else:
        test(q,prof=True)
        for folder,gpu,pin in [(q,False,False),(q,False,True),('weights',False,False),('packed',False,False),('weights',True,False),('packed',True,False),(q,False,False)]:test(folder,gpu,pin)
