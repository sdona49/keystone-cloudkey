"""Rebuild a converted weight file from the original download: rebuild.py RECIPE SOURCE OUT"""
import hashlib
import json
import mmap
import os
import sys
from functools import lru_cache

import numpy as np


def floats(src, offset, *shape):
    return np.frombuffer(src, "<f4", int(np.prod(shape)), offset).reshape(shape)


def f4(x):
    """Round to float32, but keep computing in float64."""
    return x.astype("<f4").astype("f8")


@lru_cache(maxsize=1)  # its two halves are asked for one after the other
def int8(src, offset, rows, cols):
    """Each row of a matrix as whole numbers from -127 to 127, and what to multiply them by. float64, then round once."""
    scale, whole = np.empty(rows, "<f4"), np.empty((rows, cols), "i1")
    for a in range(0, rows, 1024):  # in parts: the largest matrix would need 600 MB at once
        w = floats(src, offset + a * cols * 4, min(1024, rows - a), cols).astype("f8")
        scale[a:a + len(w)] = np.abs(w).max(1) / 127
        whole[a:a + len(w)] = np.rint(w / scale[a:a + len(w), None].astype("f8")).clip(-127, 127)
    return scale, whole


def parts(ops, src):
    for op in ops:
        if isinstance(op, str):
            yield bytes.fromhex(op)
        elif op[0] == "c":
            yield src[op[1]:op[1] + op[2]]
        elif op[0] == "t":
            yield floats(src, *op[1:]).T.tobytes()
        elif op[0] == "h":  # half precision
            yield floats(src, op[1], op[2] // 4).astype("<f2").tobytes()
        elif op[0] == "u8f":  # 8-bit weights back to float32
            w = np.frombuffer(src, "u1", op[2], op[1]).astype("f8")
            yield ((w - op[3]) * op[4]).astype("<f4").tobytes()
        elif op[0] == "x80":  # 0..255 to -128..127
            yield (np.frombuffer(src, "u1", op[2], op[1]) ^ 0x80).tobytes()
        elif op[0] == "s8":
            yield int8(src, *op[1:])[0].tobytes()
        elif op[0] == "q8":
            yield int8(src, *op[1:])[1].T.tobytes()
        else:  # fcbn: the same float32 steps as pnnx's fuse_linear_batchnorm1d
            # 32-bit ARM vector code rounds float32 differently, so compute each step in float64 and round once.
            w, b, gain, beta, mean, var, rows, cols = op[1:]
            weight, bias = floats(src, w, rows, cols).astype("f8"), floats(src, b, rows).astype("f8")
            g, be, m, v = (floats(src, o, rows).astype("f8") for o in (gain, beta, mean, var))
            s = f4(np.sqrt(f4(v + float(np.float32(1e-5)))))
            k, a = f4(g / s), f4(be - g * m / s)
            yield (weight * k[:, None]).astype("<f4").tobytes()
            yield (f4(bias * k) + a).astype("<f4").tobytes()


def apply(ops, src):
    return b"".join(parts(ops, src))


if __name__ == "__main__":
    recipe, source, target = sys.argv[1:4]
    r = json.load(open(recipe))
    with open(source, "rb") as f, open(target + ".part", "wb") as out:
        src = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
        assert hashlib.sha256(src).hexdigest() == r["source_sha256"], "unexpected source file " + source
        made = hashlib.sha256()
        for part in parts(r["ops"], src):
            made.update(part)
            out.write(part)
    assert made.hexdigest() == r["sha256"], "rebuilt weights differ: " + target
    os.replace(target + ".part", target)
