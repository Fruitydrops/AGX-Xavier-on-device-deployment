"""Use a single physical warp with four independent original warp accumulators."""
def transform(text):
    start=text.index('    for (int kbx = tid / (qi/vdr);')
    end=text.index('    __shared__ float tmp_shared[',start)
    loop=text[start:end]
    dot=loop[loop.index('        const int kby'):].rstrip()[:-1]
    dot=dot.replace('tmp[j][i]', 'sums[v][i]').replace('tmp_gate[j][i]', 'gates[v][i]')
    body='''    if constexpr (nwarps == 1 && ncols_dst == 1 && (type == GGML_TYPE_Q4_K || type == GGML_TYPE_Q6_K)) {
        float sums[4][rows_per_cuda_block] = {};
        float gates[4][rows_per_cuda_block] = {};
        for (int base = tid / (qi/vdr); base < blocks_per_row_x; base += 4*blocks_per_iter) {
#pragma unroll
            for (int v = 0; v < 4; ++v) {
                const int kbx = base + v*blocks_per_iter;
                if (kbx >= blocks_per_row_x) continue;
'''+'\n'.join('        '+line for line in dot.splitlines())+'''
            }
        }
#pragma unroll
        for (int i=0; i<rows_per_cuda_block; ++i) {
            tmp[0][i] = sums[0][i];
            tmp_gate[0][i] = gates[0][i];
#pragma unroll
            for (int v=1; v<4; ++v) {
                tmp[0][i] += sums[v][i];
                tmp_gate[0][i] += gates[v][i];
            }
        }
    } else {
'''+loop+'    }\n'
    return text[:start]+body+text[end:]
