# Source after changing into tts/longcat/. All inference assets live on persistent storage.
assets="$PWD/../../models/longcat"
bin="$PWD/../../.tools/${FF_LC_RUNTIME:-longcat}/audiocpp_cli"
export LD_LIBRARY_PATH="${bin%/*}${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
[[ -x $bin && -s $assets/longcat.gguf && -s $assets/S.wav ]] || {
    echo 'Missing LongCat runtime or model assets; see tts/longcat/README.md' >&2
    exit 1
}
