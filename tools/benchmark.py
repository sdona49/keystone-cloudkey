"""Time Keystone's models on this device, with the runtime and files it really uses. Started by benchmark.sh."""
import os, statistics, sys, time, urllib.request
from pathlib import Path

import numpy as np
import onnxruntime as ort
from keystone.ncnn_runtime import NcnnSession, ncnn_files

M, THREADS = Path("/var/lib/keystone/models"), 4
MODELS = [  # what it does, model file
    ("Picture to search vector (MobileCLIP2-S0)", "mobileclip2-s0/vision_model.onnx"),
    ("Find faces (SCRFD 2.5G)", "face/buffalo_m/det_2.5g.onnx"),
    ("Recognise one face (ArcFace MobileFaceNet)", "face/w600k_mbf.onnx"),
    ("Find licence plates (YOLOX tiny)", "lpr/plate_yolox_tiny_640.onnx"),
    ("Read one plate (CCT XS)", "lpr/cct_xs_v2_global.onnx"),
    ("Search text to vector (MobileCLIP2-S0)", "mobileclip2-s0/text_model_quantized.onnx"),
]


def busy():
    with urllib.request.urlopen("http://127.0.0.1:8088/metrics", timeout=5) as r:
        return sum(float(l.split()[1]) for l in r.read().decode().splitlines() if l.startswith(("keystone_jobs_active", "keystone_jobs_queued")))


def feed(session, size):
    rng, out = np.random.default_rng(0), {}
    for i in session.get_inputs():
        if "int64" in i.type or "int32" in i.type:
            shape = [d if isinstance(d, int) and d > 0 else k for d, k in zip(i.shape, (1, 77))]
            a = np.ones(shape, np.int64 if "int64" in i.type else np.int32)
            if "ids" in i.name:
                a[:] = 320; a[0, 0] = 49406; a[0, -1] = 49407
            out[i.name] = a
        else:
            shape = [d if isinstance(d, int) and d > 0 else (1 if k == 0 else size) for k, d in enumerate(i.shape)]
            u8 = "uint8" in i.type
            out[i.name] = rng.integers(0, 255, shape, dtype=np.uint8) if u8 else rng.random(shape, dtype=np.float32)
    return out


def measure(session, data, seconds=6, least=5):
    session.run(None, data)  # the first run also allocates memory, so it is not counted
    ts, end = [], time.perf_counter() + seconds
    while len(ts) < least or time.perf_counter() < end:
        t = time.perf_counter(); session.run(None, data); ts.append(time.perf_counter() - t)
    return "%.2f s" % statistics.median(ts) if statistics.median(ts) >= 1 else "%.0f ms" % (1000 * statistics.median(ts))


open("/proc/self/oom_score_adj", "w").write("1000")  # if memory runs out, stop this and not Keystone
ort.set_default_logger_severity(4)
if busy():
    sys.exit("Keystone is working on an event. Try again when it is idle.")
o = ort.SessionOptions(); o.log_severity_level = 4; o.intra_op_num_threads = THREADS
o.add_session_config_entry("session.intra_op.allow_spinning", "0")
print("| Model | As installed | Input | Same file on ONNX Runtime |\n| --- | --- | --- | --- |", flush=True)
for what, path in MODELS:
    onnx = ort.InferenceSession(str(M / path), o, providers=["CPUExecutionProvider"])
    files, first = ncnn_files(M / path), onnx.get_inputs()[0]
    if files:
        fast = NcnnSession(files, onnx, threads=THREADS)  # also checks its output against ONNX Runtime
        size = fast.get_inputs()[0].shape[2]
        ours = measure(fast, feed(fast, size))
        fixed = first.shape[2] if isinstance(first.shape[2], int) else size
        data = feed(onnx, size)
        other = measure(onnx, data, 0, 7) + ("" if fixed == size else " (at %dx%d)" % (fixed, fixed))
        print("| %s | **%s** (ncnn) | %dx%d | %s |" % (what, ours, size, size, other), flush=True)
        del fast
    else:
        data = feed(onnx, 0)
        shape = data[first.name].shape[1:]
        shape = "%d tokens" % shape if len(shape) == 1 else "%dx%d" % (shape[1], shape[0])
        print("| %s | **%s** (ONNX Runtime) | %s | same |" % (what, measure(onnx, data), shape), flush=True)
    del onnx
if busy():
    print("\nAn event came in during the test, so some of these times are too high. Run it again.")
