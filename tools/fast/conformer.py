"""Rebuild a NeMo FastConformer encoder as a small ONNX graph for one clip at a time, with this folder's fast operators.

    conformer.py ENCODER.onnx OUT [run]

The published graphs carry masks and shape arithmetic for batches, which cost as much time as the maths on a slow CPU.
Input "x" float[1, mels, T]; output "h" float[T/8, width], or log-odds per word piece if the graph has a CTC layer.
"""
import re
import sys

import numpy as np
from onnx import TensorProto

from graph import RELU, RUN, SWISH, Graph, OnnxFile

LONGEST = 201  # steps of 80 ms: clips of up to 16 seconds


def positions(width):
    """Sines and cosines for places LONGEST-1 down to -(LONGEST-1)."""
    at = np.arange(LONGEST - 1, -LONGEST, -1)[:, None] * np.exp(np.arange(0, width, 2) * -(np.log(10000) / width))
    table = np.empty((2 * LONGEST - 1, width), "f4")
    table[:, ::2], table[:, 1::2] = np.sin(at), np.cos(at)
    return table


def build(source, run=RUN):
    g, w = Graph(source, run), source.weight
    add = g.add
    linear = lambda x, n, act=0: g.mul(x, w(n + "/MatMul"), source.bias(n + "/MatMul"), act)
    flat = lambda x, n, act=0: g.mul(x, w(n + "/Conv").squeeze().turn(1, 0), w(n + "/Conv", 2), act)
    norm = lambda x, n: g.norm(x, w(n + "/LayerNormalization"), w(n + "/LayerNormalization", 2))
    p = "/pre_encode/conv/conv."
    x = g.op("Unsqueeze", g.op("Transpose", "x", perm=[0, 2, 1]), add(np.array([1])))
    x = g.op("Relu", g.op("Conv", x, add(w(p + "0/Conv")), add(w(p + "0/Conv", 2)), pads=[1] * 4, strides=[2, 2]))
    for deep, wide in (("2", "3"), ("5", "6")):
        k = w(p + deep + "/Conv")
        x = g.op("Conv", x, add(k), add(w(p + deep + "/Conv", 2)), pads=[1] * 4, strides=[2, 2], group=k.shape[0])
        x = g.op("Transpose", flat(g.op("Transpose", x, perm=[0, 2, 3, 1]), p + wide, RELU), perm=[0, 3, 1, 2])
    bins, width = w("/pre_encode/out/MatMul").shape
    x = linear(g.op("Reshape", g.op("Transpose", x, perm=[0, 2, 1, 3]), add(np.array([-1, bins]))), "/pre_encode/out")
    if any(n.startswith("/pos_enc/Mul") for n in source.node):  # the graph multiplies by the square root of the width
        x = g.op("Mul", x, add(np.array(width ** .5, "f4")))
    # Each layer multiplies the positions by its own matrix, which is nearly a tenth of the work, so those products are
    # stored, and a clip takes the middle of the table it needs.
    t = g.op("Shape", x, start=0, end=1)
    begin, end, zero = g.op("Sub", add(np.array([LONGEST])), t), g.op("Add", add(np.array([LONGEST - 1])), t), add(np.array([0]))
    half, table = add(np.array(.5, "f4")), positions(width)
    layers = 1 + max(int(m.group(1)) for m in (re.match(r"/layers\.(\d+)/", n) for n in source.node) if m)

    def feed(x, n):
        y = linear(linear(norm(x, n.replace("feed", "norm_feed")), n + "/linear1", SWISH), n + "/linear2")
        return g.op("Add", x, g.op("Mul", half, y))

    for i in range(layers):
        n = f"/layers.{i}/"
        x = feed(x, n + "feed_forward1")
        y, a = norm(x, n + "norm_self_att"), n + "self_attn/"
        u, v = (source.tensor(next(k for k in source.const if k.endswith(f"layers.{i}.self_attn.pos_bias_{z}"))) for z in "uv")
        m = w(a + "linear_pos/MatMul")
        stored = g.outside(["p", *m.how(), LONGEST], (table.astype("f8") @ m.a).astype("<f2"), sure=False)
        y = g.ck("RelAttention", *(linear(y, a + "linear_" + z) for z in "qkv"),
                 g.op("Cast", g.op("Slice", stored, begin, end, zero), to=TensorProto.FLOAT), add(u), add(v))
        x = g.op("Add", x, linear(y, a + "linear_out"))
        c = n + "conv/"
        y = flat(norm(x, n + "norm_conv"), c + "pointwise_conv1")
        y = g.ck("ConvMiddle", y, add(w(c + "depthwise_conv/Conv").squeeze().turn(1, 0)), add(w(c + "depthwise_conv/Conv", 2)))
        x = g.op("Add", x, flat(y, c + "pointwise_conv2"))
        x = norm(feed(x, n + "feed_forward2"), n + "norm_out")
    if any(n.startswith("/decoder_layers/decoder_layers.0/Conv") for n in source.node):
        x = flat(x, "/decoder_layers/decoder_layers.0")
    g.name("h")
    return g, source.graph.input[0].type.tensor_type.shape.dim[1].dim_value


if __name__ == "__main__":
    graph, mels = build(OnnxFile(sys.argv[1]), int(sys.argv[3]) if len(sys.argv) > 3 else RUN)
    graph.save(sys.argv[2], [("x", TensorProto.FLOAT, [1, mels, None])], [("h", TensorProto.FLOAT, None)])
