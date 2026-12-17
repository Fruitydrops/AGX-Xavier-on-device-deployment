import onnxruntime as ort,numpy as np,sys,json,os,math
from collections import Counter
from pathlib import Path
os.chdir(sys.argv[1]);o=ort.SessionOptions();o.enable_profiling=True;o.add_session_config_entry("session.disable_prepacking","1");o.graph_optimization_level=ort.GraphOptimizationLevel.ORT_DISABLE_ALL;o.intra_op_num_threads=4
s=ort.InferenceSession('fm_decoder.onnx',o,providers=['CPUExecutionProvider'])
x=np.ones((1,517,100),'f');s.run(None,dict(t=np.array(.3,'f'),x=x,text_condition=x,speech_condition=x,guidance_scale=np.array(1.,'f')))
p=Path(s.end_profiling());events=json.loads(p.read_text());p.unlink();counts=Counter();flops=Counter();dims=Counter()
for e in events:
 a=e['args'];op=a.get('op_name')
 if op not in ('MatMul','Gemm','Conv') or not a.get('input_type_shape'):continue
 if len(a["input_type_shape"])<2: print(e["name"],a);break
 i,j=[list(f.values())[0] for f in a['input_type_shape'][:2]];z=list(a['output_type_shape'][0].values())[0]
 k=math.prod(j[1:]) if op=='Conv' else i[-1];flops[op]+=2*math.prod(z)*k;counts[op]+=1;dims[str((i,j,z))]+=1
print(counts,flops,sum(flops.values())/1e9,dims.most_common(4))
