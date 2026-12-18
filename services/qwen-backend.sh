# Source from a launcher. Default to the persistent SM72 single-warp kernel.
if [[ -z ${FF_QWEN_BACKEND:-} ]]; then
    case ${FF_QWEN_ORDERED:-} in
        1) FF_QWEN_BACKEND=ordered ;;
        0) FF_QWEN_BACKEND=stock ;;
        *) FF_QWEN_BACKEND=fast ;;
    esac
fi
export FF_QWEN_BACKEND
qwen_lib=''
case $FF_QWEN_BACKEND in
    stock) ;;
    fast|ordered)
        qwen_lib=$(realpath "$(dirname "${BASH_SOURCE[0]}")/../.tools/qwen-$FF_QWEN_BACKEND/libggml-cuda.so.0") ;;
    graph|w[1248]r*)
        [[ $FF_QWEN_BACKEND =~ ^(graph|w[1248]r[0124](q[12])?o?)$ ]] || exit 2
        qwen_lib=/dev/shm/ff-qwen/$FF_QWEN_BACKEND/libggml-cuda.so.0 ;;
    *) echo 'Invalid Qwen backend' >&2; exit 2 ;;
esac
[[ -z $qwen_lib || -s $qwen_lib ]] || { echo "Missing $qwen_lib" >&2; exit 2; }
