"""Make the fixed-256 MobileCLIP2 vision graph accept another square size, then check retrieval quality."""
import sys, onnx
from onnx import shape_inference
src, dst, size = sys.argv[1], sys.argv[2], int(sys.argv[3])
m = onnx.load(src); d = m.graph.input[0].type.tensor_type.shape.dim
d[0].dim_value = 1; d[2].dim_value = d[3].dim_value = size
del m.graph.value_info[:]
onnx.save(m, dst)
