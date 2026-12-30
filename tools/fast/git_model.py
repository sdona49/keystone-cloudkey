"""Export Microsoft's GIT describers (base or large, MIT licence) with this folder's fast operators.

    git_model.py pytorch_model.bin OUTDIR [run]

look.onnx: picture float[1, 3, 224, 224] -> what the sentence writer remembers of it: k, v float[layers, T, 768]
say.onnx:  a word, its place, k, v -> log-odds of the next word, and k, v one longer
"""
import os
import sys

import numpy as np
from onnx import TensorProto as T

from graph import GELU, QUICK_GELU, RUN, Graph, TorchFile


class Git(Graph):
    def linear(self, x, name, act=0):
        t = self.source.tensor
        return self.mul(x, t(name + ".weight").turn(1, 0), t(name + ".bias"), act)

    def ln(self, x, name, eps=1e-5):
        return self.norm(x, self.source.tensor(name + ".weight"), self.source.tensor(name + ".bias"), eps)

    def attention(self, q, k, v, heads):
        return self.ck("Attention", q, k, v, heads=heads)


def writer(g, x, i, past=None):
    """One layer of the sentence writer."""
    p = f"git.encoder.layer.{i}."
    q, k, v = (g.linear(x, p + "attention.self." + n) for n in ("query", "key", "value"))
    if past:
        k, v = g.op("Concat", past[0], k, axis=0), g.op("Concat", past[1], v, axis=0)
    x = g.ln(g.op("Add", x, g.linear(g.attention(q, k, v, 12), p + "attention.output.dense")), p + "attention.output.LayerNorm", 1e-12)
    y = g.linear(g.linear(x, p + "intermediate.dense", GELU), p + "output.dense")
    return g.ln(g.op("Add", x, y), p + "output.LayerNorm", 1e-12), k, v


def main(checkpoint, out, run=RUN):
    source = TorchFile(checkpoint)
    sd, t = source.state, source.tensor
    V = "git.image_encoder.vision_model."
    size = lambda prefix: 1 + max(int(k[len(prefix):].split(".")[0]) for k in sd if k.startswith(prefix))
    g = Git(source, run)
    patch = t(V + "embeddings.patch_embedding.weight")
    width, step = patch.shape[0], patch.shape[2]
    x = g.op("Conv", "image", g.add(patch), strides=[step, step], kernel_shape=[step, step])
    x = g.op("Transpose", g.op("Reshape", x, g.add(np.array([width, -1]))), perm=[1, 0])
    x = g.op("Concat", g.op("Unsqueeze", g.add(t(V + "embeddings.class_embedding")), g.add(np.array([0]))), x, axis=0)
    x = g.ln(g.op("Add", x, g.add(t(V + "embeddings.position_embedding.weight"))), V + "pre_layrnorm")
    for i in range(size(V + "encoder.layers.")):
        p = V + f"encoder.layers.{i}."
        y = g.ln(x, p + "layer_norm1")
        y = g.attention(*(g.linear(y, p + f"self_attn.{n}_proj") for n in "qkv"), width // 64)
        x = g.op("Add", x, g.linear(y, p + "self_attn.out_proj"))
        x = g.op("Add", x, g.linear(g.linear(g.ln(x, p + "layer_norm2"), p + "mlp.fc1", QUICK_GELU), p + "mlp.fc2"))
    P = "git.visual_projection.visual_projection."
    x = g.ln(g.linear(g.ln(x, V + "post_layernorm"), P + "0"), P + "1")
    layers, ks, vs = size("git.encoder.layer."), [], []
    for i in range(layers):
        x, k, v = writer(g, x, i)
        ks.append(g.op("Unsqueeze", k, g.add(np.array([0]))))
        vs.append(g.op("Unsqueeze", v, g.add(np.array([0]))))
    g.op("Concat", *ks, axis=0), g.op("Concat", *vs, axis=0)
    g.name("k", "v")
    mem = [layers, None, 768]
    g.save(out + "/look", [("image", T.FLOAT, [1, 3, 224, 224])], [(n, T.FLOAT, mem) for n in "kv"])
    g = Git(source, run)
    E = "git.embeddings."
    x = g.op("Cast", g.op("Gather", g.add(t(E + "word_embeddings.weight"), half=True), "tok"), to=T.FLOAT)
    x = g.ln(g.op("Add", x, g.op("Gather", g.add(t(E + "position_embeddings.weight")), "pos")), E + "LayerNorm", 1e-12)
    each = g.add(np.ones(layers, "i8"))
    k0, v0, ks, vs = g.op("Split", "k", each, outputs=layers, axis=0), g.op("Split", "v", each, outputs=layers, axis=0), [], []
    first = g.add(np.array([0]))
    for i in range(layers):
        x, k, v = writer(g, x, i, (g.op("Squeeze", k0[i], first), g.op("Squeeze", v0[i], first)))
        ks.append(g.op("Unsqueeze", k, first))
        vs.append(g.op("Unsqueeze", v, first))
    g.linear(x, "output")
    g.name("logits")
    g.op("Concat", *ks, axis=0), g.op("Concat", *vs, axis=0)
    g.name("k2", "v2")
    g.save(out + "/say", [("tok", T.INT64, [1]), ("pos", T.INT64, [1]), ("k", T.FLOAT, mem), ("v", T.FLOAT, mem)],
           [("logits", T.FLOAT, [1, None]), ("k2", T.FLOAT, mem), ("v2", T.FLOAT, mem)])


if __name__ == "__main__":
    os.makedirs(sys.argv[2], exist_ok=True)
    main(sys.argv[1], sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else RUN)
