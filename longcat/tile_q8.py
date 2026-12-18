"""Apply paired Q8_0 tile geometry to the pinned SM72-only audio.cpp build."""
from pathlib import Path
import hashlib

path = Path('external/ggml/src/ggml-cuda/mmq.cuh')
raw = path.read_bytes()
if hashlib.sha256(raw).hexdigest() != '627131dda23115e916c6ad7efc206b151f8c23733088ee1b233d89dabefaeb40':
    raise SystemExit('Unexpected mmq.cuh; use pristine pinned audio.cpp source')
s = raw.decode()

def replace(old, new, count):
    global s
    if s.count(old) != count:
        raise SystemExit('Unexpected MMQ layout: ' + old)
    s = s.replace(old, new)

# This checkout builds only LongCat SM72. Never apply to llama.cpp's separate ggml.
key = 'template <ggml_type type, int mmq_x, bool need_check, bool fixup>\r\nstatic __device__ __forceinline__ void mul_mat_q_process_tile('
replace(key, '''// Split each 128-row tile into two 64-row halves. Schedule all first halves
// before all second halves so Stream-K splits K at the same rows in both sets.
// Main output, partial output and fixup MUST agree on the physical destination.
template <ggml_type type>
static __device__ __forceinline__ int ff_tile_row(int tile, int rows) {
    if (type != GGML_TYPE_Q8_0 || (rows & 1)) return tile;
    return tile < rows/2 ? 2*tile : 2*tile - rows + 1;
}

''' + key, 1)
replace('= get_mmq_y_device();', '= type == GGML_TYPE_Q8_0 ? 64 : get_mmq_y_device();', 3)
replace('= get_mmq_y_host(cc);', '= type == GGML_TYPE_Q8_0 ? 64 : get_mmq_y_host(cc);', 2)
replace('const int it = tmp2.x;', 'const int it = ff_tile_row<type>(tmp2.x, nty);', 3)
replace('const int nsm = ggml_cuda_info().devices[id].nsm;',
        'const int nsm = (type == GGML_TYPE_Q8_0 ? 2 : 1) * ggml_cuda_info().devices[id].nsm;', 1)
path.write_bytes(s.encode())
