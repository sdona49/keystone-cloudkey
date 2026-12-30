"""Rebuild a converted weight file from the original download: rebuild.py RECIPE SOURCE OUT

RECIPE is a .json file. tools/ncnn_recipe.py makes one kind, for ncnn. tools/fast/graph.py makes the other, for the models
that use ck_ops.so.
"""
import hashlib
import json
import mmap
import os
import sys

import numpy as np


def floats(src, offset, *shape):
    return np.frombuffer(src, "<f4", int(np.prod(shape)), offset).reshape(shape)


def f4(x):
    """Round to float32, but keep computing in float64."""
    return x.astype("<f4").astype("f8")


def parts(ops, src):
    for op in ops:
        if isinstance(op, str):
            yield bytes.fromhex(op)
        elif op[0] == "c":
            yield src[op[1]:op[1] + op[2]]
        elif op[0] == "t":
            yield floats(src, *op[1:]).T.tobytes()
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


# ---------------------------------------------------------------- weights for ck_ops.so

STEPS, NR = 16, 16


def positions(width, longest):
    """Sines and cosines for places longest-1 down to -(longest-1), as in Transformer-XL."""
    at = np.arange(longest - 1, -longest, -1)[:, None] * np.exp(np.arange(0, width, 2) * -(np.log(10000) / width))
    table = np.empty((2 * longest - 1, width), "f4")
    table[:, ::2], table[:, 1::2] = np.sin(at), np.cos(at)
    return table


def tensor(src, at, kind, shape, zero, scale, perm):
    return np.frombuffer(src, "<" + kind, int(np.prod(shape)), at).reshape(shape).transpose(perm)


def real(a, zero, scale):
    return a if a.dtype == np.float32 else (a.astype("f8") - zero) * scale


def whole(w, run, clip):
    """w [K, N] in float64 -> (whole numbers of 63 at most, one scale per column).

    Each column gets as many steps as possible, such that ``run`` products in a row always fit in 16 bits when the inputs
    are at most 63 too. Numbers beyond ``clip`` times the column's largest are cut off there.
    """
    limit = (np.abs(w).max(0) + 1e-12) * clip
    u = np.clip(w / limit, -1, 1)
    heaviest = np.add.reduceat(np.abs(u), range(0, len(w), run)).max(0)
    steps = np.floor(np.minimum(63, (32767 // 63 - run / 2) / heaviest))  # rounding adds half a step each at worst
    return np.rint(u * steps).astype("i1"), (limit / steps).astype("<f4")


def pack(q):
    """[K, N] -> [N/16, K, 16]: sixteen columns side by side, both sizes filled up with zeros."""
    out = np.zeros((-(-len(q) // STEPS) * STEPS, -(-q.shape[1] // NR) * NR), "i1")
    out[:len(q), :q.shape[1]] = q
    return out.reshape(len(out), -1, NR).transpose(1, 0, 2)


def piece(op, src, scales):
    """One tensor of the weight file, a few columns at a time so that a large matrix needs little memory."""
    m, (zero, scale) = tensor(src, *op[1:7]), op[4:6]
    if op[0] == "w":  # as float32 or float16
        yield real(m, zero, scale).astype("<" + op[7]).tobytes()
    elif op[0] == "p":  # the positions, times the matrix
        yield (positions(len(m), op[7]) @ np.ascontiguousarray(real(m, zero, scale).astype("f4"))).astype("<f2").tobytes()
    elif op[0] == "q":  # whole numbers for ck_ops.so
        scales.clear()
        for c in range(0, m.shape[1], NR * 16):
            q, s = whole(real(m[:, c:c + NR * 16], zero, scale).astype("f8"), *op[7:9])
            scales.append(s.tobytes())
            yield pack(q).tobytes()
    else:  # "s": what to multiply the whole numbers just before this by
        yield from scales


def fast(r, src, out):
    checks, scales, size = [], [], 0
    for op in r["ops"]:
        size += out.write(b"\0" * (-size % r["align"]))
        made = hashlib.sha256()
        for part in piece(op, src, scales):
            made.update(part)
            size += out.write(part)
        if op[0] != "p":  # each kind of processor rounds these a little differently
            checks.append(made.hexdigest()[:16])
    return hashlib.sha256("".join(checks).encode()).hexdigest() == r["check"]


def plain(r, src, out):
    made = hashlib.sha256()
    for part in parts(r["ops"], src):
        made.update(part)
        out.write(part)
    return made.hexdigest() == r["sha256"]


if __name__ == "__main__":
    recipe, source, target = sys.argv[1:4]
    with open(recipe, encoding="utf-8") as f:
        r = json.load(f)
    with open(source, "rb") as f, open(target + ".part", "wb") as out:
        src, file = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ), hashlib.sha256()
        for i in range(0, len(src), 1 << 20):
            file.update(src[i:i + (1 << 20)])
        assert file.hexdigest() == r["source_sha256"], "unexpected source file " + source
        assert (fast if "check" in r else plain)(r, src, out), "rebuilt weights differ: " + target
    os.replace(target + ".part", target)
