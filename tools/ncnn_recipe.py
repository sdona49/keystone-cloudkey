"""Describe converted ncnn weights as operations on the original ONNX download, so no weights are published.

Usage: ncnn_recipe.py ONNX_DIR NCNN_DIR OUT_DIR   (needs numpy and onnx; run on a workstation)

Operations: "hex" literal, ["c", offset, bytes] copy, ["t", offset, rows, cols] transpose,
["fcbn", w, b, gain, beta, mean, var, rows, cols] fully connected layer fused with its batch norm.
deploy/rebuild.py applies them on the Cloud Key. Every result is checked by SHA-256.
"""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import onnx
from onnx import numpy_helper

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "deploy"))
from rebuild import apply

MODELS = {  # ncnn weights: original ONNX file, largest literal allowed
    "f320.bin": ("det_500m.onnx", 64),
    "plate_yolox_tiny_640.ncnn.bin": ("plate_det.onnx", 43000),  # YOLOX grid coordinates and strides, not weights
    "v192.bin": ("mc2s0_vision_fp32.onnx", 64),
    "yolox_nano.ncnn.bin": ("yolox_nano.onnx", 600),
    "w600k_mbf.ncnn.bin": ("w600k_mbf.onnx", 256),
}


def recipe(raw, src, model):
    spans, at_file = [], {}
    for tensor in model.graph.initializer:
        a = numpy_helper.to_array(tensor)
        if a.dtype != np.float32 or a.nbytes < 64:
            continue
        data = a.astype("<f4").tobytes()
        source = src.find(data)
        if source < 0:
            continue
        at_file[tensor.name] = (source, a.shape)
        forms = [(["c", source, len(data)], data)]
        if a.ndim == 2:
            forms.append((["t", source, *a.shape], a.T.astype("<f4").tobytes()))
        for op, d in forms:
            at = raw.find(d)
            while at >= 0:
                spans.append((at, len(d), op))
                at = raw.find(d, at + len(d))
    if "fc.weight" in at_file:
        var = next(k for k in at_file if k.startswith("features.running_var"))
        shape = at_file["fc.weight"][1]
        op = ["fcbn", *(at_file[k][0] for k in ("fc.weight", "fc.bias", "features.weight", "features.bias", "features.running_mean", var)), *shape]
        d = apply([op], src)
        at = raw.find(d)
        print("  fused layer", "found" if at >= 0 else "NOT reproduced")
        if at >= 0:
            spans.append((at, len(d), op))
    ops, pos = [], 0
    for at, size, op in sorted(spans, key=lambda s: (s[0], -s[1])):
        if at < pos:
            continue
        if at > pos:
            ops.append(raw[pos:at].hex())
        ops.append(op)
        pos = at + size
    if pos < len(raw):
        ops.append(raw[pos:].hex())
    return ops


def main(onnx_dir, ncnn_dir, out_dir):
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, (original, limit) in MODELS.items():
        raw, src = (ncnn_dir / name).read_bytes(), (onnx_dir / original).read_bytes()
        ops = recipe(raw, src, onnx.load(onnx_dir / original))
        literals = [len(op) // 2 for op in ops if isinstance(op, str)]
        assert apply(ops, src) == raw, name
        assert max(literals, default=0) <= limit, f"{name}: literal of {max(literals)} bytes may contain weights"
        print(name, "operations", len(ops), "literal bytes", sum(literals))
        (out_dir / (name + ".json")).write_text(json.dumps({
            "source_sha256": hashlib.sha256(src).hexdigest(), "sha256": hashlib.sha256(raw).hexdigest(), "ops": ops,
        }))


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:4]))
