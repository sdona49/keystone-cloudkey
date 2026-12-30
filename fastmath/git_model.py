"""Export Microsoft's GIT describers (base or large, MIT licence) with this folder's fast operators.

    git_model.py pytorch_model.bin OUTDIR [run]

look.onnx: picture float[1, 3, 224, 224] -> what the sentence writer remembers of it: k, v float[layers, T, 768]
say.onnx:  a word, its place, k, v -> log-odds of the next word, and k, v one longer
"""
import os
import sys

import numpy as np
import onnx
import torch
from onnx import TensorProto as T, helper, numpy_helper

from convert import RUN, pack, quantize

QUICK_GELU, GELU = 2, 4


class Graph:
    def __init__(self, weights, run):
        self.sd, self.run, self.nodes, self.inits, self.made, self.count = weights, run, [], [], {}, 0

    def add(self, a):
        a = np.ascontiguousarray(a)
        key = (a.dtype.str, a.shape, a.tobytes())
        if key not in self.made:
            self.made[key] = f"c{len(self.made)}"
            self.inits.append(numpy_helper.from_array(a, self.made[key]))
        return self.made[key]

    def op(self, kind, *inputs, outputs=1, domain="", **attributes):
        out = [f"t{self.count + i}" for i in range(outputs)]
        self.count += outputs
        self.nodes.append(helper.make_node(kind, list(inputs), out, domain=domain, **attributes))
        return out[0] if outputs == 1 else out

    def linear(self, x, name, act=0):
        q, s = quantize(self.sd[name + ".weight"].T.astype("f8"), self.run)
        b = self.sd.get(name + ".bias")
        return self.op("QMatMul", x, self.add(pack(q)), self.add(s), *([self.add(b)] if b is not None else []), domain="ck", run=self.run, act=act)

    def norm(self, x, name, eps=1e-5):
        return self.op("LayerNormalization", x, self.add(self.sd[name + ".weight"]), self.add(self.sd[name + ".bias"]), axis=-1, epsilon=eps)

    def attention(self, q, k, v, heads):
        return self.op("Attention", q, k, v, domain="ck", heads=heads)

    def save(self, path, inputs, outputs):
        g = helper.make_graph(self.nodes, "git", inputs, outputs, self.inits)
        m = helper.make_model(g, opset_imports=[helper.make_opsetid("", 17), helper.make_opsetid("ck", 1)], ir_version=8)
        if os.path.exists(path + ".data"):
            os.remove(path + ".data")
        onnx.save(m, path, save_as_external_data=True, location=os.path.basename(path) + ".data", size_threshold=1024)
        print(path, os.path.getsize(path + ".data") >> 20, "MB,", len(g.node), "nodes")


def writer(g, x, i, past=None):
    """One layer of the sentence writer."""
    p = f"git.encoder.layer.{i}."
    q, k, v = (g.linear(x, p + "attention.self." + n) for n in ("query", "key", "value"))
    if past:
        k, v = g.op("Concat", past[0], k, axis=0), g.op("Concat", past[1], v, axis=0)
    x = g.norm(g.op("Add", x, g.linear(g.attention(q, k, v, 12), p + "attention.output.dense")), p + "attention.output.LayerNorm", 1e-12)
    y = g.linear(g.linear(x, p + "intermediate.dense", GELU), p + "output.dense")
    return g.norm(g.op("Add", x, y), p + "output.LayerNorm", 1e-12), k, v


def main(checkpoint, out, run=RUN):
    sd = {k: v.float().numpy() for k, v in torch.load(checkpoint, map_location="cpu", weights_only=True).items() if v.is_floating_point()}
    V = "git.image_encoder.vision_model."
    size = lambda prefix: 1 + max(int(k[len(prefix):].split(".")[0]) for k in sd if k.startswith(prefix))
    g = Graph(sd, run)
    patch = sd[V + "embeddings.patch_embedding.weight"]
    width, step = patch.shape[0], patch.shape[2]
    x = g.op("Conv", "image", g.add(patch), strides=[step, step], kernel_shape=[step, step])
    x = g.op("Transpose", g.op("Reshape", x, g.add(np.array([width, -1]))), perm=[1, 0])
    x = g.op("Concat", g.add(sd[V + "embeddings.class_embedding"].reshape(1, width)), x, axis=0)
    x = g.norm(g.op("Add", x, g.add(sd[V + "embeddings.position_embedding.weight"])), V + "pre_layrnorm")
    for i in range(size(V + "encoder.layers.")):
        p = V + f"encoder.layers.{i}."
        y = g.norm(x, p + "layer_norm1")
        y = g.attention(*(g.linear(y, p + f"self_attn.{n}_proj") for n in "qkv"), width // 64)
        x = g.op("Add", x, g.linear(y, p + "self_attn.out_proj"))
        x = g.op("Add", x, g.linear(g.linear(g.norm(x, p + "layer_norm2"), p + "mlp.fc1", QUICK_GELU), p + "mlp.fc2"))
    P = "git.visual_projection.visual_projection."
    x = g.norm(g.linear(g.norm(x, V + "post_layernorm"), P + "0"), P + "1")
    layers, ks, vs = size("git.encoder.layer."), [], []
    for i in range(layers):
        x, k, v = writer(g, x, i)
        ks.append(g.op("Unsqueeze", k, g.add(np.array([0]))))
        vs.append(g.op("Unsqueeze", v, g.add(np.array([0]))))
    g.op("Concat", *ks, axis=0), g.op("Concat", *vs, axis=0)
    g.nodes[-2].output[0], g.nodes[-1].output[0] = "k", "v"
    pic, mem = helper.make_tensor_value_info("image", T.FLOAT, [1, 3, 224, 224]), [layers, None, 768]
    g.save(out + "/look.onnx", [pic], [helper.make_tensor_value_info(n, T.FLOAT, mem) for n in "kv"])
    g = Graph(sd, run)
    E = "git.embeddings."
    x = g.op("Cast", g.op("Gather", g.add(sd[E + "word_embeddings.weight"].astype("<f2")), "tok"), to=T.FLOAT)
    x = g.norm(g.op("Add", x, g.op("Gather", g.add(sd[E + "position_embeddings.weight"][:64]), "pos")), E + "LayerNorm", 1e-12)
    each = g.add(np.ones(layers, "i8"))
    k0, v0, ks, vs = g.op("Split", "k", each, outputs=layers, axis=0), g.op("Split", "v", each, outputs=layers, axis=0), [], []
    first = g.add(np.array([0]))
    for i in range(layers):
        x, k, v = writer(g, x, i, (g.op("Squeeze", k0[i], first), g.op("Squeeze", v0[i], first)))
        ks.append(g.op("Unsqueeze", k, first))
        vs.append(g.op("Unsqueeze", v, first))
    g.linear(x, "output")
    g.nodes[-1].output[0] = "logits"
    g.op("Concat", *ks, axis=0), g.op("Concat", *vs, axis=0)
    g.nodes[-2].output[0], g.nodes[-1].output[0] = "k2", "v2"
    info = helper.make_tensor_value_info
    g.save(out + "/say.onnx", [info("tok", T.INT64, [1]), info("pos", T.INT64, [1]), info("k", T.FLOAT, mem), info("v", T.FLOAT, mem)],
           [info("logits", T.FLOAT, [1, None]), info("k2", T.FLOAT, mem), info("v2", T.FLOAT, mem)])


if __name__ == "__main__":
    os.makedirs(sys.argv[2], exist_ok=True)
    main(sys.argv[1], sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else RUN)
