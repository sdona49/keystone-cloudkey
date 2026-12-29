"""Rebuild a converted ncnn weight file from the original ONNX download: rebuild.py RECIPE ONNX OUT"""
import hashlib
import json
import sys

import numpy as np


def floats(src, offset, *shape):
    return np.frombuffer(src, "<f4", int(np.prod(shape)), offset).reshape(shape)


def f4(x):
    """Round to float32, but keep computing in float64."""
    return x.astype("<f4").astype("f8")


def apply(ops, src):
    out = []
    for op in ops:
        if isinstance(op, str):
            out.append(bytes.fromhex(op))
        elif op[0] == "c":
            out.append(src[op[1]:op[1] + op[2]])
        elif op[0] == "t":
            out.append(floats(src, *op[1:]).T.tobytes())
        else:  # fcbn: the same float32 steps as pnnx's fuse_linear_batchnorm1d
            # 32-bit ARM vector code rounds float32 differently, so compute each step in float64 and round once.
            w, b, gain, beta, mean, var, rows, cols = op[1:]
            weight, bias = floats(src, w, rows, cols).astype("f8"), floats(src, b, rows).astype("f8")
            g, be, m, v = (floats(src, o, rows).astype("f8") for o in (gain, beta, mean, var))
            s = f4(np.sqrt(f4(v + float(np.float32(1e-5)))))
            k, a = f4(g / s), f4(be - g * m / s)
            out.append((weight * k[:, None]).astype("<f4").tobytes())
            out.append((f4(bias * k) + a).astype("<f4").tobytes())
    return b"".join(out)


if __name__ == "__main__":
    recipe, onnx, target = sys.argv[1:4]
    r, src = json.load(open(recipe)), open(onnx, "rb").read()
    assert hashlib.sha256(src).hexdigest() == r["source_sha256"], "unexpected source file " + onnx
    data = apply(r["ops"], src)
    assert hashlib.sha256(data).hexdigest() == r["sha256"], "rebuilt weights differ: " + target
    open(target, "wb").write(data)
