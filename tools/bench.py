"""bench.py MODEL THREADS RUNS [cpu|xnn] [size] [batch] -- one JSON line per model: load, best/median run, RSS."""
import json, resource, statistics, sys, time
import numpy as np, onnxruntime as ort

path, threads, runs = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
ep = sys.argv[4] if len(sys.argv) > 4 else "cpu"
size = int(sys.argv[5]) if len(sys.argv) > 5 else 0
ort.set_default_logger_severity(4)
o = ort.SessionOptions(); o.log_severity_level = 4
o.intra_op_num_threads = 1 if ep == "xnn" else threads
o.add_session_config_entry("session.intra_op.allow_spinning", "0")
prov = [("XnnpackExecutionProvider", {"intra_op_num_threads": str(threads)}), "CPUExecutionProvider"] if ep == "xnn" else ["CPUExecutionProvider"]
t = time.time(); s = ort.InferenceSession(path, o, providers=prov); load = time.time() - t
rng = np.random.default_rng(0)
feed = {}
name = path.rsplit("/", 1)[-1]
for i in s.get_inputs():
    shape = [d if isinstance(d, int) and d > 0 else None for d in i.shape]
    if "waveform" in i.name: shape = [15600]
    elif i.name == "sr": feed[i.name] = np.array(16000, np.int64); continue
    elif i.name == "state": shape = [2, 1, 128]
    elif name.startswith("silero"): shape = [1, 576]
    elif "input_ids" in i.name or "attention_mask" in i.name: shape = [1, 77] if "tiny" not in name else [1, 16]
    elif len(shape) == 4:
        default = 256 if name.startswith("mc2") else 224 if "clip" in name else 640
        shape = [v if v else (1 if k == 0 else 3 if k == 1 else (size or default)) for k, v in enumerate(shape)]
    else: shape = [v or {0: 1, 1: 80, 2: 3000}[k] for k, v in enumerate(shape)]
    if "int64" in i.type:
        a = np.ones(shape, np.int64)
        if "input_ids" in i.name: a[:] = 320; a[0, 0] = 49406; a[0, -1] = 49407
        feed[i.name] = a
    elif "int32" in i.type: feed[i.name] = np.ones(shape, np.int32)
    elif "uint8" in i.type: feed[i.name] = rng.integers(0, 255, shape, dtype=np.uint8)
    else: feed[i.name] = rng.standard_normal(shape, dtype=np.float32)
ts = []
for _ in range(runs):
    t = time.time(); y = s.run(None, feed); ts.append(time.time() - t)
print(json.dumps(dict(m=name, ep=ep, th=threads, shape=[list(v.shape) for v in feed.values()][0], load=round(load, 2), best=round(min(ts), 3),
      med=round(statistics.median(ts), 3), first=round(ts[0], 3), rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss // 1024,
      finite=all(bool(np.isfinite(v).all()) for v in y if v.dtype.kind == "f"))), flush=True)
