"""Rewrite an ONNX model so that its large constant matrix products use ck.QMatMul: convert.py IN.onnx OUT.onnx [bits]

Weights become whole numbers of at most 63, with one scale per column. Pointwise convolutions become matrix products too.
"""
import sys

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

STEPS, NR = 16, 16


def quantize(w, top=63):
    """w [K, N] -> (whole numbers, scale per column). Tries a few clipping points and keeps the least squared error."""
    peak = np.abs(w).max(0) + 1e-12
    best, scale = np.full(w.shape[1], np.inf), peak / top
    for clip in (1, .95, .9, .85, .8, .75, .7, .65, .6, .55, .5):
        s = peak * clip / top
        e = ((np.clip(np.rint(w / s), -top, top) * s - w) ** 2).sum(0)
        scale = np.where(e < best, s, scale)
        best = np.minimum(e, best)
    return np.clip(np.rint(w / scale), -top, top).astype("i1"), scale.astype("f4")


def pack(q):
    k, n = q.shape
    kp, panels = -(-k // STEPS) * STEPS, -(-n // NR)
    out = np.zeros((panels, kp, NR), "i1")
    for p in range(panels):
        part = q[:, p * NR:(p + 1) * NR]
        out[p, :k, :part.shape[1]] = part
    return out


def safe_run(q):
    """The most steps whose sum fits in 16 bits whatever the input is: inputs are at most 63."""
    a = np.abs(pack(q).astype("i4")).transpose(1, 0, 2).reshape(-1, STEPS, -(-q.shape[1] // NR) * NR).sum(1)
    run = 1
    while run * 2 <= len(a) and run < 8:
        n = -(-len(a) // (run * 2)) * run * 2
        if np.pad(a, ((0, n - len(a)), (0, 0))).reshape(-1, run * 2, a.shape[1]).sum(1).max() * 63 > 32767:
            break
        run *= 2
    assert a.max() * 63 <= 32767
    return run * STEPS


def convert(m, top=63, least=4096):
    g = m.graph
    const = {t.name: t for t in g.initializer}
    for n in g.node:
        if n.op_type == "Constant" and n.attribute[0].name == "value":
            const[n.output[0]] = n.attribute[0].t
    users = {}
    for n in g.node:
        for x in n.input:
            users.setdefault(x, []).append(n)
    ends = {o.name for o in g.output}
    made, new, skip, macs, packed, runs = [], [], set(), 0, {}, {}

    def add(name, a):
        made.append(numpy_helper.from_array(a, name))
        return name

    def weights(key, w):
        nonlocal macs
        macs += w.size
        if key not in packed:
            q, s = quantize(w.astype("f8"), top)
            base = f"ck_{len(packed)}"
            packed[key] = add(base + "_w", pack(q)), add(base + "_s", s), safe_run(q)
            runs[packed[key][2]] = runs.get(packed[key][2], 0) + 1
        return packed[key]

    for n in g.node:
        if id(n) in skip:
            continue
        if n.op_type == "MatMul" and n.input[1] in const and len(const[n.input[1]].dims) == 2 and np.prod(const[n.input[1]].dims) >= least:
            wn, sn, run = weights(n.input[1], numpy_helper.to_array(const[n.input[1]]))
            inputs, out = [n.input[0], wn, sn], n.output[0]
            after = users.get(out, [])
            if len(after) == 1 and after[0].op_type == "Add" and out not in ends:
                other = [x for x in after[0].input if x != out]
                if other and other[0] in const and list(const[other[0]].dims) == [const[n.input[1]].dims[1]]:
                    inputs.append(add(out + "_bias", numpy_helper.to_array(const[other[0]]).astype("f4")))
                    out = after[0].output[0]
                    skip.add(id(after[0]))
            new.append(helper.make_node("QMatMul", inputs, [out], domain="ck", run=run))
            continue
        if n.op_type == "Gemm" and n.input[1] in const and np.prod(const[n.input[1]].dims) >= least:
            a = {x.name: helper.get_attribute_value(x) for x in n.attribute}
            if not a.get("transA") and a.get("alpha", 1) == 1 and a.get("beta", 1) == 1:
                w = numpy_helper.to_array(const[n.input[1]])
                wn, sn, run = weights(n.input[1], w.T if a.get("transB") else w)
                b = [add(n.output[0] + "_bias", numpy_helper.to_array(const[n.input[2]]).astype("f4").reshape(-1))] if len(n.input) > 2 else []
                new.append(helper.make_node("QMatMul", [n.input[0], wn, sn, *b], n.output, domain="ck", run=run))
                continue
        if n.op_type == "Conv" and n.input[1] in const and len(const[n.input[1]].dims) == 3 and const[n.input[1]].dims[2] == 1 \
                and const[n.input[1]].dims[0] * const[n.input[1]].dims[1] >= least:
            a = {x.name: helper.get_attribute_value(x) for x in n.attribute}
            if a.get("group", 1) == 1 and not any(a.get("pads", [])) and a.get("strides", [1]) == [1]:
                wn, sn, run = weights(n.input[1], numpy_helper.to_array(const[n.input[1]])[:, :, 0].T)
                b = [add(n.output[0] + "_bias", numpy_helper.to_array(const[n.input[2]]).astype("f4"))] if len(n.input) > 2 else []
                o = n.output[0]
                new += [helper.make_node("Transpose", [n.input[0]], [o + "_a"], perm=[0, 2, 1]),
                        helper.make_node("QMatMul", [o + "_a", wn, sn, *b], [o + "_b"], domain="ck", run=run),
                        helper.make_node("Transpose", [o + "_b"], [o], perm=[0, 2, 1])]
                continue
        new.append(n)
    del g.node[:]
    g.node.extend(new)
    g.initializer.extend(made)
    used = {x for n in g.node for x in n.input} | ends
    keep = [t for t in g.initializer if t.name in used]
    del g.initializer[:]
    g.initializer.extend(keep)
    live = [n for n in g.node if n.op_type != "Constant" or n.output[0] in used]
    del g.node[:]
    g.node.extend(live)
    m.opset_import.append(helper.make_opsetid("ck", 1))
    print(f"{len(packed)} matrices, {macs / 1e6:.1f} million weights, products added per 16 bits: {runs}")
    return m


if __name__ == "__main__":
    top = int(sys.argv[3]) if len(sys.argv) > 3 else 63
    m = convert(onnx.load(sys.argv[1]), top)
    name = sys.argv[2].rsplit("/", 1)[-1] + ".data"
    import os
    if os.path.exists(sys.argv[2] + ".data"):
        os.remove(sys.argv[2] + ".data")
    onnx.save(m, sys.argv[2], save_as_external_data=True, location=name, size_threshold=4096)
