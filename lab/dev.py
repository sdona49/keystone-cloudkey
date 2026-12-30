"""On the Cloud Key: time speech models. dev.py FOLDER KIND ENCODER WAV [threads]"""
import os, resource, sys, time, wave
open("/proc/self/oom_score_adj", "w").write("1000")
sys.path.insert(0, "/srv/fast")
import numpy as np, onnxruntime as ort
from nemo import *
kind, enc, wav = sys.argv[1:4]; th = int(sys.argv[4]) if len(sys.argv) > 4 else 4
def S(f):
    o = ort.SessionOptions(); o.intra_op_num_threads = th; o.log_severity_level = 4; o.enable_cpu_mem_arena = False
    if "prof" in sys.argv: o.enable_profiling = True; o.profile_file_prefix = "/tmp/prof"
    o.register_custom_ops_library("/srv/fast/qa7.so"); return ort.InferenceSession(f, o, providers=["CPUExecutionProvider"])
t = time.time(); d = os.path.dirname(enc) + "/"; v = tokens(d + "tokens.txt")
s = [S(enc)] + ([S(d + "decoder.int8.onnx"), S(d + "joiner.int8.onnx")] if kind == "tdt" else [])
m = Ctc(s[0], v) if kind == "ctc" else Transducer(*s, v, 128)
print("load %.1f s" % (time.time() - t), flush=True)
with wave.open(wav) as w: x = np.frombuffer(w.readframes(w.getnframes()), "<i2").astype("f4") / 32768
total = 0
for i in range(0, len(x), 192000):
    p = x[i:i + 192000]; t = time.time(); f = m.features(p); u = time.time() - t; text = m(p); e = time.time() - t; total += e
    print("%.1f s of sound: %.1f s (features %.2f) %s" % (len(p) / 16000, e, u, text[:90]), flush=True)
print("all %.1f s of sound: %.1f s, peak %d MB" % (len(x) / 16000, total, resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024))
if "prof" in sys.argv:
    import json, collections
    c = collections.Counter(); n = collections.Counter()
    for q in json.load(open(s[0].end_profiling())):
        if q.get("cat") == "Node" and q["name"].endswith("kernel_time"): c[q["args"]["op_name"]] += q["dur"] / 1e6; n[q["args"]["op_name"]] += 1
    print(*("%s %.2f s x%d" % (a, b, n[a]) for a, b in c.most_common(14)), sep="\n")
