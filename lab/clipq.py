"""Find the right photo among N from COCO val2017 by one of its captions: clipq.py N MODEL[@SIZE]..."""
import json, random, sys, time
import numpy as np, onnxruntime as ort
from PIL import Image
from tokenizers import Tokenizer
sys.path[:0] = ["."]
N = int(sys.argv[1]); a = json.load(open("data/annotations/captions_val2017.json")); caps = {}
for c in a["annotations"]: caps.setdefault(c["image_id"], c["caption"])
ids = sorted(caps); random.Random(0).shuffle(ids); ids = ids[:N]
tok = Tokenizer.from_file("clip/tokenizer.json"); tok.no_padding(); tok.enable_truncation(77)
def S(f):
    o = ort.SessionOptions(); o.log_severity_level = 3; o.register_custom_ops_library("./q86.so"); return ort.InferenceSession(f, o)
def prep(im, size):
    w, h = im.size; s = size / min(w, h); im = im.resize((max(size, round(w * s)), max(size, round(h * s))), Image.Resampling.BICUBIC); w, h = im.size
    l, t = (w - size) // 2, (h - size) // 2; return (np.asarray(im.crop((l, t, l + size, t + size)), "f4") / 255).transpose(2, 0, 1)[None]
n = lambda x: x / np.linalg.norm(x, axis=-1, keepdims=True)
for spec in sys.argv[2:]:
    m, _, size = spec.partition("@"); d, _, kind = m.partition(":"); suffix = "_" + kind if kind else ""
    try:
        v, t = S(f"clip/{d}/vision_model{suffix}.onnx"), S(f"clip/{d}/text_model{suffix if kind != 'x' else ''}.onnx")
        size = int(size or (v.get_inputs()[0].shape[2] if isinstance(v.get_inputs()[0].shape[2], int) else 256))
        mean, std = (np.array((.48145466, .4578275, .40821073), "f4"), np.array((.26862954, .26130258, .27577711), "f4")) if d == "B" else (0, 1)
        t0 = time.time(); I = []
        for i in ids: x = prep(Image.open(f"data/val2017/{i:012d}.jpg").convert("RGB"), size); I.append(v.run(None, {v.get_inputs()[0].name: ((x - np.reshape(mean, (-1, 1, 1))) / np.reshape(std, (-1, 1, 1))).astype("f4")})[0][0])
        t1 = time.time() - t0; T = []
        for i in ids:
            e = tok.encode(caps[i].lower()).ids; full = e + [0] * (77 - len(e)); f = {}
            for k in t.get_inputs(): f[k.name] = np.array([full if "ids" in k.name or "text" in k.name else [1] * len(e) + [0] * (77 - len(e))], "i8" if "64" in k.type else "i4")
            T.append(next(y for y in t.run(None, f) if y.ndim == 2)[0])
        sim = n(np.array(T)) @ n(np.array(I)).T; r = (sim > np.diag(sim)[:, None]).sum(1)
        print(f"{spec} at {size}: right photo first {100*np.mean(r<1):.0f}%, in the top 5 {100*np.mean(r<5):.0f}%  ({t1/N:.2f} s a photo, width {len(I[0])})", flush=True)
    except Exception as e: print(spec, "ERR", str(e)[:300], flush=True)
