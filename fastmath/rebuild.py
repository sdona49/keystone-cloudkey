"""Make a model's weight file from the original download: rebuild.py NAME.json NAME.aux DOWNLOAD NAME.bin   (needs numpy)"""
import hashlib
import json
import mmap
import os
import sys

import numpy as np

STEPS, NR = 16, 16


def positions(width, longest):
    at = np.arange(longest - 1, -longest, -1)[:, None] * np.exp(np.arange(0, width, 2) * -(np.log(10000) / width))
    table = np.empty((2 * longest - 1, width), "f4")
    table[:, ::2], table[:, 1::2] = np.sin(at), np.cos(at)
    return table


def tensor(src, how):
    at, kind, shape, zero, scale, perm = how
    return np.frombuffer(src, "<" + kind, int(np.prod(shape)), at).reshape(shape).transpose(perm)


def real(a, how):
    return a if a.dtype == np.float32 else (a.astype("f8") - how[3]) * how[4]


def part(op, src, aux):
    """One piece of the weight file, in blocks of rows so that a large matrix needs little memory."""
    if op[0] == "a":  # kept with the recipe
        yield aux[op[1]:op[1] + op[2]]
    elif op[0] == "w":  # as float32 or float16
        yield real(tensor(src, op[1:7]), op[1:7]).astype("<" + op[7]).tobytes()
    elif op[0] == "p":  # sines and cosines of the positions, times the matrix
        m = tensor(src, op[1:7])
        yield (positions(len(m), op[7]) @ np.ascontiguousarray(real(m, op[1:7]).astype("f4"))).astype("<f2").tobytes()
    else:  # "q": whole numbers, sixteen columns side by side
        m = tensor(src, op[1:7])
        k, n = m.shape
        scale = np.frombuffer(aux, "<f4", n, op[7]).astype("f8")
        top = np.frombuffer(aux, "i1", n, op[8]).astype("f8")
        for c in range(0, n, NR * 16):
            w = real(m[:, c:c + NR * 16], op[1:7])
            q = np.clip(np.rint(w / scale[c:c + NR * 16]), -top[c:c + NR * 16], top[c:c + NR * 16])
            out = np.zeros((-(-k // STEPS) * STEPS, -(-w.shape[1] // NR) * NR), "i1")
            out[:k, :w.shape[1]] = q
            yield out.reshape(len(out), -1, NR).transpose(1, 0, 2).tobytes()


def main(recipe, aux, source, target):
    with open(recipe) as f:
        r = json.load(f)
    with open(aux, "rb") as f:
        aux = f.read()
    checks, size = [], 0
    with open(source, "rb") as f, open(target + ".part", "wb") as out:
        src = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
        whole = hashlib.sha256()
        for i in range(0, len(src), 1 << 20):
            whole.update(src[i:i + (1 << 20)])
        assert whole.hexdigest() == r["source_sha256"], "unexpected file " + source
        for op in r["ops"]:
            size += out.write(b"\0" * (-size % r["align"]))
            made = hashlib.sha256()
            for piece in part(op, src, aux):
                made.update(piece)
                size += out.write(piece)
            if op[0] != "p":  # rounded differently by different processors
                checks.append(made.hexdigest()[:16])
    assert hashlib.sha256("".join(checks).encode()).hexdigest() == r["check"], "the rebuilt weights differ: " + target
    os.replace(target + ".part", target)


if __name__ == "__main__":
    main(*sys.argv[1:5])
