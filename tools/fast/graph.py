"""Build ONNX graphs for ck_ops.c whose weights can be made again from the original download.

Graph.save writes NAME.onnx (no weights), NAME.bin (the weights, to compare with) and NAME.json, which tells
deploy/rebuild.py how to make NAME.bin from the download.
"""
import hashlib
import json
import os
import struct
import sys
import zipfile

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../deploy"))
import rebuild  # noqa: E402

RUN = 32  # products added up in 16 bits before they are widened to 32
SWISH, QUICK_GELU, RELU, GELU = 1, 2, 3, 4


class Tensor:
    """Float weights, and where they are in the download."""

    def __init__(self, whole, at, zero=0, scale=1.0, perm=None):
        self.whole, self.at, self.zero, self.scale, self.perm = whole, at, zero, scale, perm or list(range(whole.ndim))

    @property
    def a(self):
        a = self.whole.transpose(self.perm)
        return a if self.whole.dtype == np.float32 else ((a.astype("f8") - self.zero) * self.scale)

    @property
    def shape(self):
        return tuple(self.whole.shape[i] for i in self.perm)

    def turn(self, *perm):
        return Tensor(self.whole, self.at, self.zero, self.scale, [self.perm[i] for i in perm])

    def squeeze(self):
        assert self.perm == list(range(self.whole.ndim))
        return Tensor(self.whole.squeeze(), self.at, self.zero, self.scale)

    def how(self):
        return [self.at, self.whole.dtype.str[1:], list(self.whole.shape), self.zero, self.scale, self.perm]


class OnnxFile:
    """Weights by node of a float or an 8-bit (quantize_dynamic) ONNX file."""

    def __init__(self, path):
        with open(path, "rb") as f:
            self.raw = f.read()
        self.sha = hashlib.sha256(self.raw).hexdigest()
        g = onnx.load_from_string(self.raw).graph
        self.graph, self.const = g, {t.name: t for t in g.initializer}
        self.node = {n.name: n for n in g.node}
        self.made = {o: n for n in g.node for o in n.output}

    def tensor(self, name):
        t = self.const[name]
        whole = numpy_helper.to_array(t)
        at = self.raw.find(whole.tobytes())
        assert at > 0, name
        if not name.endswith("_quantized"):
            return Tensor(whole, at)
        zero, scale = (numpy_helper.to_array(self.const[name[:-9] + s]) for s in ("zero_point", "scale"))
        return Tensor(whole, at, int(zero), float(scale))

    def weight(self, name, i=1):
        n = self.node.get(name) or self.node[name + "_quant"]
        if n.op_type in ("ConvInteger", "MatMulInteger") and i == 2:  # its bias comes later, in its own node
            add = next((m for m in self.graph.node if m.op_type == "Add" and any(x.startswith(name + "_output_0_bias_reshape") for x in m.input)), None)
            if not add:
                return None
            shaped = self.made[next(x for x in add.input if x.startswith(name + "_output_0_bias_reshape"))]
            return self.tensor(shaped.input[0])
        return self.tensor(n.input[i]) if len(n.input) > i else None

    def bias(self, name):
        n = self.node.get(name[:-6] + "Add")
        x = next((x for x in n.input if x in self.const), None) if n else None
        return self.tensor(x) if x else None


class TorchFile:
    """Weights by name of a PyTorch checkpoint, which is a zip file without compression."""

    def __init__(self, path):
        import torch
        with open(path, "rb") as f:
            self.raw = f.read()
        self.sha, sizes = hashlib.sha256(self.raw).hexdigest(), {}
        for i in zipfile.ZipFile(path).infolist():
            if "/data/" in i.filename:
                n, e = struct.unpack("<HH", self.raw[i.header_offset + 26:i.header_offset + 30])
                sizes.setdefault(i.file_size, []).append(i.header_offset + 30 + n + e)
        self.state = {k: v.numpy() for k, v in torch.load(path, map_location="cpu", weights_only=True).items() if v.is_floating_point()}
        self.sizes = sizes

    def tensor(self, name):
        if name not in self.state:
            return None
        b = self.state[name].tobytes()
        return Tensor(self.state[name], next(o for o in self.sizes[len(b)] if self.raw[o:o + len(b)] == b))


def quantize(w, run=RUN):
    """w [K, N] -> (whole numbers, one scale per column, clip). Tries a few clips and keeps the least squared error."""
    tries = []
    for clip in (1, .9, .8, .7, .6, .5):
        q, s = rebuild.whole(w, run, clip)
        tries.append(((((q * s.astype("f8") - w) / (np.abs(w).max(0) + 1e-12)) ** 2).sum(), clip, q, s))
    _, clip, q, s = min(tries, key=lambda t: t[0])
    assert np.add.reduceat(np.abs(q.astype("i4")), range(0, len(w), run)).max() * 63 <= 32767
    return q, s, clip


class Graph:
    def __init__(self, source, run=RUN):
        self.source, self.run = source, run
        self.nodes, self.inits, self.made, self.count = [], [], {}, 0
        self.ops, self.data, self.size, self.unsure = [], [], 0, []

    def outside(self, op, a, sure=True):
        """Put ``a`` in the weight file; ``op`` tells rebuild.py how to make it."""
        a = np.ascontiguousarray(a)
        gap = -self.size % 64
        t = TensorProto(name=f"w{len(self.inits)}", data_type=helper.np_dtype_to_tensor_dtype(a.dtype), dims=a.shape, data_location=TensorProto.EXTERNAL)
        for k, v in (("location", "NAME"), ("offset", str(self.size + gap)), ("length", str(a.nbytes))):
            t.external_data.add(key=k, value=v)
        self.ops.append(op)
        self.data += [b"\0" * gap, a.tobytes()]
        self.size += gap + a.nbytes
        if not sure:
            self.unsure.append(len(self.ops) - 1)
        self.inits.append(t)
        return t.name

    def add(self, a, half=False):
        if isinstance(a, Tensor):
            key = ("tensor", a.at, tuple(a.perm), half)
            if key not in self.made:
                self.made[key] = self.outside(["w", *a.how(), "f2" if half else "f4"], a.a.astype("<f2" if half else "<f4"))
            return self.made[key]
        a = np.ascontiguousarray(a)
        key = (a.dtype.str, a.shape, a.tobytes())
        if key not in self.made:
            assert a.nbytes <= 512, "larger ones should come from the download"
            self.inits.append(numpy_helper.from_array(a, f"w{len(self.inits)}"))
            self.made[key] = self.inits[-1].name
        return self.made[key]

    def op(self, kind, *inputs, outputs=1, domain="", **attributes):
        out = [f"t{self.count + i}" for i in range(outputs)]
        self.count += outputs
        self.nodes.append(helper.make_node(kind, list(inputs), out, domain=domain, **attributes))
        return out[0] if outputs == 1 else out

    def ck(self, kind, *inputs, **attributes):
        return self.op(kind, *inputs, domain="ck", **attributes)

    def mul(self, x, w, b=None, act=0):
        """x times w [K, N] plus b, then an activation."""
        q, s, clip = quantize(w.a.astype("f8"), self.run)
        how = [*w.how(), self.run, clip]
        w, scales = self.outside(["q", *how], rebuild.pack(q)), self.outside(["s", *how], s)
        return self.ck("QMatMul", x, w, scales, *([self.add(b)] if b is not None else []), run=self.run, act=act)

    def norm(self, x, weight, bias, eps=1e-5):
        return self.op("LayerNormalization", x, self.add(weight), self.add(bias), axis=-1, epsilon=eps)

    def name(self, *names):
        for n, node in zip(names, self.nodes[-len(names):]):
            node.output[0] = n

    def save(self, path, inputs, outputs):
        info = lambda v: helper.make_tensor_value_info(v[0], v[1], v[2])
        base = os.path.basename(path)
        for t in self.inits:
            for e in t.external_data:
                e.value = base + ".bin" if e.value == "NAME" else e.value
        g = helper.make_graph(self.nodes, base, [info(v) for v in inputs], [info(v) for v in outputs], self.inits)
        onnx.save(helper.make_model(g, opset_imports=[helper.make_opsetid("", 17), helper.make_opsetid("ck", 1)], ir_version=8), path + ".onnx")
        parts = [(hashlib.sha256(d).hexdigest()[:16]) for d in self.data[1::2]]
        recipe = {"source_sha256": self.source.sha, "align": 64, "ops": self.ops,
                  "check": hashlib.sha256("".join(p for i, p in enumerate(parts) if i not in self.unsure).encode()).hexdigest()}
        with open(path + ".json", "w") as f:
            json.dump(recipe, f, separators=(",", ":"))
        with open(path + ".bin", "wb") as f:
            f.writelines(self.data)
        print(f"{path}: {self.size >> 20} MB of weights, {len(self.nodes)} nodes")
