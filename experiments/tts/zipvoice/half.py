import sys,onnx,onnxruntime as ort
from onnxruntime.transformers.float16 import convert_float_to_float16
from pathlib import Path
base=Path(sys.argv[1]);m=onnx.load(base/'fm_decoder.onnx')
print(ort.__version__,onnx.__version__)
m=convert_float_to_float16(m,keep_io_types=False,op_block_list=["RandomNormalLike"],disable_shape_infer=False)
onnx.checker.check_model(m);onnx.save(m,base/'half.onnx')
