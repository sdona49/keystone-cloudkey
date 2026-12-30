"""Rebuild a NeMo FastConformer encoder as a small ONNX graph for one clip at a time, with this folder's fast operators.

    conformer.py ENCODER.onnx OUT.onnx [run]

The published graphs carry masks and shape arithmetic for batches, which cost as much time as the maths on a slow CPU.
Input "x" float[1, mels, T]; output "h" float[T/8, width], or log-odds per word piece if the graph has a CTC layer.
"""
import os
import re
import sys

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

from convert import RUN, pack, quantize

SWISH, RELU = 1, 3
LONGEST = 201  # steps of 80 ms: clips of up to 16 seconds


class Build:
    def __init__(self, source, run):
        g = source.graph
        self.const = {t.name: t for t in g.initializer}
        self.by_name = {n.name: n for n in g.node}
        self.names = list(self.by_name)
        self.nodes, self.inits, self.run, self.count = [], [], run, 0

    def weight(self, node, i=1):
        return numpy_helper.to_array(self.const[self.by_name[node].input[i]]).astype("f4")

    def bias(self, node):
        """Of a matrix product: the vector its Add node adds."""
        n = self.by_name.get(re.sub("MatMul$", "Add", node))
        return next((numpy_helper.to_array(self.const[x]).astype("f4") for x in n.input if x in self.const), None) if n else None

    def add(self, a, name=None):
        self.count += 1
        name = name or f"c{self.count}"
        self.inits.append(numpy_helper.from_array(np.ascontiguousarray(a), name))
        return name

    def op(self, kind, *inputs, domain="", **attributes):
        self.count += 1
        out = f"v{self.count}"
        self.nodes.append(helper.make_node(kind, list(inputs), [out], domain=domain, **attributes))
        return out

    def mul(self, x, w, b=None, act=0):
        q, s = quantize(w.astype("f8"), self.run)
        return self.op("QMatMul", x, self.add(pack(q)), self.add(s), *([self.add(b)] if b is not None else []), domain="ck", run=self.run, act=act)

    def linear(self, x, node, act=0):
        return self.mul(x, self.weight(node), self.bias(node), act)

    def pointwise(self, x, node, act=0):
        return self.mul(x, self.weight(node)[..., 0].T if self.weight(node).ndim == 3 else self.weight(node)[..., 0, 0].T,
                        self.weight(node, 2) if len(self.by_name[node].input) > 2 else None, act)

    def norm(self, x, node):
        return self.op("LayerNormalization", x, self.add(self.weight(node)), self.add(self.weight(node, 2)), axis=-1, epsilon=1e-5)


def build(source, run=RUN):
    b = Build(source, run)
    add = b.add
    p = "/pre_encode/conv/conv."
    x = b.op("Unsqueeze", b.op("Transpose", "x", perm=[0, 2, 1]), add(np.array([1])))
    x = b.op("Relu", b.op("Conv", x, add(b.weight(p + "0/Conv")), add(b.weight(p + "0/Conv", 2)), pads=[1] * 4, strides=[2, 2]))
    for deep, flat in (("2", "3"), ("5", "6")):
        w = b.weight(p + deep + "/Conv")
        x = b.op("Conv", x, add(w), add(b.weight(p + deep + "/Conv", 2)), pads=[1] * 4, strides=[2, 2], group=len(w))
        x = b.op("Transpose", b.pointwise(b.op("Transpose", x, perm=[0, 2, 3, 1]), p + flat + "/Conv", RELU), perm=[0, 3, 1, 2])
    w = b.weight("/pre_encode/out/MatMul")
    x = b.op("Reshape", b.op("Transpose", x, perm=[0, 2, 1, 3]), add(np.array([-1, len(w)])))
    x = b.linear(x, "/pre_encode/out/MatMul")
    width = w.shape[1]
    scaled = [n for n in b.names if n.startswith("/pos_enc/Mul")]
    if scaled:  # the graph multiplies by the square root of the width
        x = b.op("Mul", x, add(np.array(width ** .5, "f4")))
    # Positions run from longest-1 steps of 80 ms down to -(longest-1). Each layer multiplies them by its own matrix, which
    # is nearly a tenth of the work, so those products are stored and a clip takes the middle of the table it needs.
    at = np.arange(LONGEST - 1, -LONGEST, -1)[:, None] * np.exp(np.arange(0, width, 2) * -(np.log(10000) / width))
    table = np.empty((2 * LONGEST - 1, width), "f4")
    table[:, ::2], table[:, 1::2] = np.sin(at), np.cos(at)
    t = b.op("Shape", x, start=0, end=1)
    begin, end = b.op("Sub", add(np.array([LONGEST])), t), b.op("Add", add(np.array([LONGEST - 1])), t)
    zero = add(np.array([0]))
    half = add(np.array(.5, "f4"))
    layers = 1 + max(int(m.group(1)) for m in (re.match(r"/layers\.(\d+)/", n) for n in b.names) if m)

    def feed(x, n):
        y = b.norm(x, n.replace("feed", "norm_feed") + "/LayerNormalization")
        return b.op("Add", x, b.op("Mul", half, b.linear(b.linear(y, n + "/linear1/MatMul", SWISH), n + "/linear2/MatMul")))

    for i in range(layers):
        n = f"/layers.{i}/"
        x = feed(x, n + "feed_forward1")
        a = n + "self_attn/"
        y = b.norm(x, n + "norm_self_att/LayerNormalization")
        u, w = (next(numpy_helper.to_array(b.const[k]) for k in b.const if k.endswith(f"layers.{i}.self_attn.pos_bias_{z}")).astype("f4") for z in "uv")
        y = b.op("RelAttention", *(b.linear(y, a + f"linear_{z}/MatMul") for z in "qkv"), b.op("Cast", b.op("Slice", add((table @ b.weight(a + "linear_pos/MatMul")).astype("<f2")), begin, end, zero), to=TensorProto.FLOAT), add(u), add(w), domain="ck")
        x = b.op("Add", x, b.linear(y, a + "linear_out/MatMul"))
        c = n + "conv/"
        y = b.pointwise(b.norm(x, n + "norm_conv/LayerNormalization"), c + "pointwise_conv1/Conv")
        d = b.weight(c + "depthwise_conv/Conv")
        y = b.op("ConvMiddle", y, add(d[:, 0].T), add(b.weight(c + "depthwise_conv/Conv", 2)), domain="ck")
        x = b.op("Add", x, b.pointwise(y, c + "pointwise_conv2/Conv"))
        x = b.norm(feed(x, n + "feed_forward2"), n + "norm_out/LayerNormalization")
    if "/decoder_layers/decoder_layers.0/Conv" in b.by_name:
        x = b.pointwise(x, "/decoder_layers/decoder_layers.0/Conv")
    mels = source.graph.input[0].type.tensor_type.shape.dim[1].dim_value
    b.nodes[-1].output[0] = "h"
    g = helper.make_graph(b.nodes, "fastconformer", [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, mels, None])],
                          [helper.make_tensor_value_info("h", TensorProto.FLOAT, None)], b.inits)
    return helper.make_model(g, opset_imports=[helper.make_opsetid("", 17), helper.make_opsetid("ck", 1)], ir_version=8)


if __name__ == "__main__":
    m = build(onnx.load(sys.argv[1]), int(sys.argv[3]) if len(sys.argv) > 3 else RUN)
    if os.path.exists(sys.argv[2] + ".data"):
        os.remove(sys.argv[2] + ".data")
    onnx.save(m, sys.argv[2], save_as_external_data=True, location=os.path.basename(sys.argv[2]) + ".data", size_threshold=1024)
    print(sum(t.dims[0] * t.dims[1] * 16 for t in m.graph.initializer if t.data_type == TensorProto.INT8) / 1e6, "million weights,", len(m.graph.node), "nodes")
