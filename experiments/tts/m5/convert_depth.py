import sys,onnx
from onnxruntime.transformers.float16 import convert_float_to_float16
from onnxruntime.transformers.onnx_model import OnnxModel
m=convert_float_to_float16(onnx.load(sys.argv[1]),keep_io_types=True)
OnnxModel(m).topological_sort()
onnx.checker.check_model(m)
onnx.save(m,sys.argv[2])
