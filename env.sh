# Source in Bash: source ./env.sh
ff_root=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
export CUDACXX=/usr/local/cuda-11.4/bin/nvcc
export PATH="$ff_root/.tools/cmake-3.31.6/cmake/data/bin:/usr/local/cuda-11.4/bin:$PATH"
unset ff_root
