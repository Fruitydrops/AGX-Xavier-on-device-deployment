import wave,sys,json, numpy as np,sherpa_onnx as sh
from pathlib import Path
root=Path('../../../models/asr/sense')
rec=sh.OfflineRecognizer.from_sense_voice(model=str(root/'model.int8.onnx'),tokens=str(root/'tokens.txt'),num_threads=4,language='zh',use_itn=False)
for p in sorted(Path(sys.argv[1]).glob('*.wav')):
 with wave.open(str(p)) as f:x=np.frombuffer(f.readframes(f.getnframes()),'<i2').astype('f')/32768
 s=rec.create_stream();s.accept_waveform(24000,x);rec.decode_stream(s);print(p.stem,round(len(x)/24000,2),s.result.text)
