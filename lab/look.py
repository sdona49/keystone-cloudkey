"""Score git_model.py's describer on COCO: look.py DIR N   (on the VM), or time it: look.py DIR 0 (on the Cloud Key)"""
import os, sys, time, resource
sys.path[:0] = ["r/lab", "."]
import numpy as np, onnxruntime as ort
d, n = sys.argv[1], int(sys.argv[2]); lib = "/srv/fast/qa7.so" if n == 0 else "./q86.so"
MEAN, STD = np.array((.48145466, .4578275, .40821073), "f4"), np.array((.26862954, .26130258, .27577711), "f4")
def S(f):
    o = ort.SessionOptions(); o.intra_op_num_threads = 4; o.log_severity_level = 4; o.enable_cpu_mem_arena = False
    if "prof" in sys.argv: o.enable_profiling = True; o.profile_file_prefix = "/tmp/prof"
    o.register_custom_ops_library(lib); return ort.InferenceSession(f, o, providers=["CPUExecutionProvider"])
t = time.time(); look, say = S(d + "/look.onnx"), S(d + "/say.onnx"); print("load %.1f s" % (time.time() - t))
def tell(x, vocab=None):
    t = time.time(); k, v = look.run(None, {"image": x}); a = time.time() - t; ids = [101]
    while len(ids) < 24:
        g, k, v = say.run(None, {"tok": np.array([ids[-1]]), "pos": np.array([len(ids) - 1]), "k": k, "v": v}); ids.append(int(g.argmax()))
        if ids[-1] == 102: break
    tell.t = a, time.time() - t - a, len(ids)
    return "".join(vocab[i][2:] if vocab[i].startswith("##") else " " + vocab[i] for i in ids[1:] if i != 102).strip() if vocab else ids
if n == 0:
    x = np.random.default_rng(0).normal(size=(1, 3, 224, 224)).astype("f4")
    for _ in range(3): tell(x); print("looking %.2f s, writing %.2f s for %d words" % tell.t, flush=True)
    print("peak %d MB" % (resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024))
    if "prof" in sys.argv:
        import json, collections; c = collections.Counter()
        for q in json.load(open(look.end_profiling())):
            if q.get("cat") == "Node" and q["name"].endswith("kernel_time"): c[q["args"]["op_name"]] += q["dur"] / 3e6
        print(c.most_common(8))
else:
    import json, random, re
    from PIL import Image
    src = open("r/lab/cap.py").read(); src = src[src.index("A = json"):src.index("def make")].replace("sys.argv[1]", "sys.argv[2]"); exec(src)
    vocab = open("cap/vocab.txt", encoding="utf-8").read().split("\n"); hit = tot = named = needs = 0
    for i in ids:
        im = Image.open(f"data/val2017/{i:012d}.jpg").convert("RGB").resize((224, 224), 3)
        c = tell(((np.asarray(im, "f4") / 255 - MEAN) / STD).transpose(2, 0, 1)[None], vocab); w = W(c); refs = [W(r) for r in caps[i]]
        hit += len(w & set().union(*refs)); tot += len(w)
        if sum(bool(r & PERSON) for r in refs) >= 3: needs += 1; named += bool(w & PERSON)
    print(f"{d}: names the person {100*named/needs:.0f}% of {needs}, words a person also used {100*hit/tot:.0f}%"); print(c)
