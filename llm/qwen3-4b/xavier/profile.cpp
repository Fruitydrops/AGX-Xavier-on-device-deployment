// Single-stream llama-bench diagnostic only. Do not use for throughput tests.
#include <cuda_runtime.h>
#include <dlfcn.h>
#include <cstdio>
#include <chrono>
using Clock = std::chrono::steady_clock;
static int calls, syncs;
static double wait_ms;
extern "C" cudaError_t cudaLaunchKernel(const void *f,dim3 grid,dim3 block,void **args,size_t shared,cudaStream_t stream) {
    static auto launch = reinterpret_cast<cudaError_t (*)(const void*,dim3,dim3,void**,size_t,cudaStream_t)>(dlsym(RTLD_NEXT,"cudaLaunchKernel"));
    int i=++calls;
    if (i<=3000 || i>8000) return launch(f,grid,block,args,shared,stream);
    cudaEvent_t a,b;
    cudaEventCreate(&a); cudaEventCreate(&b);
    cudaEventRecord(a,stream);
    auto rc=launch(f,grid,block,args,shared,stream);
    cudaEventRecord(b,stream); cudaEventSynchronize(b);
    float ms=0; cudaEventElapsedTime(&ms,a,b);
    Dl_info info{};
    if(dladdr(f,&info)) fprintf(stderr,"FF_K %lx %u %u %g\n",(unsigned long)f-(unsigned long)info.dli_fbase,grid.x,block.y,ms);
    cudaEventDestroy(a); cudaEventDestroy(b);
    return rc;
}
extern "C" cudaError_t cudaStreamSynchronize(cudaStream_t s) {
    static auto sync = reinterpret_cast<decltype(&cudaStreamSynchronize)>(dlsym(RTLD_NEXT,"cudaStreamSynchronize"));
    auto t=Clock::now(); auto rc=sync(s);
    if (calls>8000) {++syncs; wait_ms+=std::chrono::duration<double,std::milli>(Clock::now()-t).count();}
    return rc;
}
__attribute__((destructor)) static void summary(){fprintf(stderr,"FF_TOTAL calls=%d syncs=%d wait_ms=%g\n",calls,syncs,wait_ms);}
