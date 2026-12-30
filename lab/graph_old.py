"""Build ONNX graphs for ck_ops.c whose weights can be made again from the original download.

Graph.save writes NAME.onnx (no weights), NAME.bin (the weights, to compare with), NAME.json (how deploy/rebuild.py makes
NAME.bin from the download) and NAME.aux (what it can't take from there: mostly one scale per column).
"""
import hashlib
import json
import os
import struct
import zipfile

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

STEPS, NR, RUN = 16, 16, 32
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
    """w [K, N] -> (whole numbers, one scale and one largest number per column).

    Each column gets as many steps as possible, 63 at most, such that ``run`` products in a row always fit in 16 bits
    when the inputs are at most 63. Tries a few clipping points and keeps the least squared error.
    """
    blocks = -(-len(w) // run)
    heaviest = lambda x: np.add.reduceat(x, range(0, len(w), run)).max(0)
    peak = np.abs(w).max(0) + 1e-12
    best, scale, top = np.full(w.shape[1], np.inf), peak, np.ones(w.shape[1])
    for clip in (1, .95, .9, .85, .8, .75, .7, .65, .6, .55, .5):
        u = np.clip(w / (peak * clip), -1, 1)
        steps = np.floor(np.minimum(63, (32767 // 63 - run / 2) / heaviest(np.abs(u))))  # rounding adds half a step each at worst
        e = ((np.rint(u * steps) / steps - w / (peak * clip)) ** 2).sum(0) * (peak * clip) ** 2
        better = e < best
        scale, top, best = np.where(better, peak * clip / steps, scale), np.where(better, steps, top), np.minimum(e, best)
    scale, top = scale.astype("<f4"), top.astype("i1")
    q = np.clip(np.rint(w / scale.astype("f8")), -top.astype("f8"), top).astype("i1")
    assert heaviest(np.abs(q.astype("i4"))).max() * 63 <= 32767 and blocks
    return q, scale, top


def pack(q):
    """[K, N] -> [N/16, K, 16], both filled up with zeros: sixteen columns side by side."""
    k, n = q.shape
    out = np.zeros((-(-k // STEPS) * STEPS, -(-n // NR) * NR), "i1")
    out[:k, :n] = q
    return out.reshape(len(out), -1, NR).transpose(1, 0, 2)


class Graph:
    def __init__(self, source, run=RUN):
        self.source, self.run = source, run
        self.nodes, self.inits, self.made, self.count = [], [], {}, 0
        self.ops, self.data, self.aux, self.size, self.unsure = [], [], b"", 0, []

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
            if a.nbytes > 512:
                self.made[key] = self.outside(["a", len(self.aux), a.nbytes], a)
                self.aux += a.tobytes()
            else:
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
        q, s, top = quantize(w.a.astype("f8"), self.run)
        scales = self.add(s)
        at = self.aux.find(s.tobytes())
        self.aux += top.tobytes()
        w = self.outside(["q", *w.how(), at, len(self.aux) - len(top)], pack(q))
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
        with open(path + ".aux", "wb") as f:
            f.write(self.aux)
        with open(path + ".bin", "wb") as f:
            f.writelines(self.data)
        print(f"{path}: {self.size >> 20} MB of weights, {len(self.nodes)} nodes, {len(self.aux) >> 10} KB kept with the recipe")
