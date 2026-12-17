"""ONNX 1.17: crop the unrolled depth graph, add an exact zero vector to RVQ tables."""
import hashlib, sys
from pathlib import Path
import numpy as np
import onnx as o
from onnx import helper as h, numpy_helper as a

def read(p,sha):
    assert hashlib.sha256(p.read_bytes()).hexdigest()==sha
    return o.load(p)

def depth(src,out,k):
    m=read(src,'8e51617ed155f38fdf34ae0f852c9255aa09c96bd20ea2568a740edb6f534809');g=m.graph
    nodes={n.name:n for n in g.node};cat=nodes['/Concat_1'];assert cat.output[0]=='codes' and len(cat.input)==16
    del cat.input[k:];g.output[0].type.tensor_type.shape.dim[1].dim_value=k
    offsets=nodes['/Constant_157'].attribute[0].t
    assert np.array_equal(a.to_array(offsets),np.arange(16)*2051)
    offsets.CopyFrom(a.from_array(np.arange(k,dtype=np.int64)*2051))
    # Keep noise shape/seed identical across experiments. Eliminate dead branches and weights.
    needed={v.name for v in g.output};keep=[]
    for n in reversed(g.node):
        if needed.intersection(n.output):keep.append(n);needed.update(n.input)
    del g.node[:];g.node.extend(reversed(keep));del g.value_info[:]
    for j in reversed(range(len(g.initializer))):
        if g.initializer[j].name not in needed:del g.initializer[j]
    assert sum(n.op_type=='ArgMax' for n in g.node)==k
    o.checker.check_model(m);p=out/str(k);p.mkdir(exist_ok=True);o.save(m,p/src.name);print(k,len(g.node),flush=True)

def codec(src,out):
    m=read(src,'fa110cba017a1dd637905a11f9973f2dd142b0c749db6c64053e76ca81f2cd58');g=m.graph
    g.initializer.append(a.from_array(np.zeros((1,256),np.float32),'rvq_missing'))
    for i in range(4,16):
        j=next(j for j,n in enumerate(g.node) if n.name==f'/Gather_{i}')
        n=g.node[j];table=n.input[0];assert table==f'/Div_{i}_output_0'
        name=f'rvq_table_{i}';n.input[0]=name
        g.node.insert(j,h.make_node('Concat',[table,'rvq_missing'],[name],axis=0,name=name))
    o.checker.check_model(m);o.save(m,out/src.name)
if __name__=='__main__':
    src,dec,out=map(Path,sys.argv[1:]);out.mkdir(exist_ok=True)
    for k in (8,12,6):depth(src,out,k)
    codec(dec,out)
