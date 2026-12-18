from pathlib import Path
import collections,subprocess,sys
lib=Path.home()/'runtimes/llama.cpp-b8500/build/bin/libggml-cuda.so.0'
symbols={}
for line in subprocess.check_output(['nm','-C',str(lib)],text=True).splitlines():
    items=line.split(maxsplit=2)
    if len(items)==3 and items[1] in ('t','T'):symbols[int(items[0],16)]=items[2].split('(' if 'mul_mat_vec_q<' not in items[2] else '>(void')[0][:80]
groups=collections.defaultdict(list)
for line in Path(sys.argv[1]).read_text().splitlines():
    if line.startswith('FF_K '):
        _,pc,g,w,t=line.split();groups[symbols.get(int(pc,16),'unknown'),w].append(float(t))
    if line.startswith('FF_TOTAL'):print(line)
total=sum(map(sum,groups.values()))
for key,t in sorted(groups.items(),key=lambda p:-sum(p[1]))[:12]: print(round(100*sum(t)/total,1),len(t),key)
