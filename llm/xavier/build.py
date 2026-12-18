"""Relink private SM72 backends from b8500 build objects without editing the build."""
from pathlib import Path
import subprocess,shlex,sys,concurrent.futures
root=Path.home()/'runtimes/llama.cpp-b8500'
src=root/'ggml/src/ggml-cuda'
build=root/'build/ggml/src/ggml-cuda'
obj=Path('CMakeFiles/ggml-cuda.dir')
flags=dict(line.split(' = ',1) for line in (build/obj/'flags.make').read_text().splitlines() if line.startswith('CUDA_'))
def make(name):
    out=Path('/dev/shm/ff-qwen')/name
    out.mkdir(parents=True,exist_ok=True)
    target='ggml-cuda' if name=='graph' else 'mmvq'
    cu=out/(target+'.cu')
    text=(src/cu.name).read_text()
    def edit(a,b):
        nonlocal text
        assert text.count(a)==1,a
        text=text.replace(a,b)
    if name=='graph':
        edit('if (ggml_cuda_info().devices[cuda_ctx->device].cc < GGML_CUDA_CC_AMPERE) {','if (ggml_cuda_info().devices[cuda_ctx->device].cc < 720) {')
        text='''struct FFStats {
    unsigned capture=0, launch=0, update=0;
    ~FFStats() { fprintf(stderr,"FF_GRAPH captures=%u launches=%u updates=%u\\n",capture,launch,update); }
};
static FFStats ffstats;
'''.replace('struct FFStats','#include <cstdio>\nstruct FFStats')+text
        for op,counter in [('CUDA_CHECK(cudaGraphLaunch(', 'launch'),('CUDA_CHECK(cudaStreamBeginCapture(', 'capture'),('cudaGraphExecUpdateResult result_info;', 'update')]:
            edit(op,'++ffstats.'+counter+'; '+op)
    else:
        base,_,q6=name.rstrip('o').partition('q')
        w,r=map(int,base[1:].split('r'))
        assert w in (1,2,4,8) and r in (0,1,2,4)
        key='int calc_nwarps(ggml_type type, int ncols_dst, mmvq_parameter_table_id table_id) {'
        extra=''
        if q6:
            assert q6 in ('1','2')
            extra=f'\n    if (ncols_dst == 1 && type == GGML_TYPE_Q6_K) return {q6};'
        edit(key,key+extra+f'\n    if (ncols_dst == 1 && type == GGML_TYPE_Q4_K) return {w};')
        if r:
            for small in ('small_k',):
                lhs='= calc_rows_per_block(ncols_dst, table_id, small_k, nwarps);'
                assert text.count(lhs)==2
                text=text.replace(lhs,f'= type == GGML_TYPE_Q4_K && ncols_dst == 1 ? {r} : calc_rows_per_block(ncols_dst, table_id, small_k, nwarps);')
    if name.endswith('o'):
        from ordered import transform
        text=transform(text)
    cu.write_text(text)
    cmd=['/usr/local/cuda-11.4/bin/nvcc','-forward-unknown-to-host-compiler','-I'+str(src)]
    for k in ('DEFINES','INCLUDES','FLAGS'):cmd.extend(shlex.split(flags['CUDA_'+k]))
    with (out/'build.log').open('w') as log:
        subprocess.run(cmd+['-c',str(cu),'-o',str(cu)+'.o'],cwd=build,stdout=log,stderr=log,check=True)
        rsp=out/'objects.rsp'
        rsp.write_text((build/obj/'objects1.rsp').read_text().replace(str(obj/cu.name)+'.o',str(cu)+'.o'))
        link=shlex.split((build/obj/'link.txt').read_text())
        link[link.index('-o')+1]=str(out/'libggml-cuda.so.0')
        link[link.index('@'+str(obj/'objects1.rsp'))]='@'+str(rsp)
        subprocess.run(link,cwd=build,stdout=log,stderr=log,check=True)
    print(name,flush=True)
with concurrent.futures.ThreadPoolExecutor(4) as pool:list(pool.map(make,sys.argv[1:]))
