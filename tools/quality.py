"""Text->image retrieval on COCO val2017 captions: does the small model find the right picture?"""
import io, json, random, sys, time, urllib.request, zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np, onnxruntime as ort
from PIL import Image
from tokenizers import Tokenizer
N = 500
d = Path("coco"); d.mkdir(exist_ok=True)
ann = d / "captions_val2017.json"
if not ann.exists():
    z = zipfile.ZipFile(io.BytesIO(urllib.request.urlopen("http://images.cocodataset.org/annotations/annotations_trainval2017.zip", timeout=600).read()))
    ann.write_bytes(z.read("annotations/captions_val2017.json"))
a = json.loads(ann.read_text()); caps = {}
for c in a["annotations"]: caps.setdefault(c["image_id"], c["caption"])
ids = sorted(caps); random.Random(0).shuffle(ids); ids = ids[:N]
def fetch(i):
    p = d / f"{i:012d}.jpg"
    if not p.exists(): p.write_bytes(urllib.request.urlopen(f"http://images.cocodataset.org/val2017/{p.name}", timeout=60).read())
    return Image.open(p).convert("RGB")
imgs = list(ThreadPoolExecutor(16).map(fetch, ids))
def prep(im, size, mean, std):
    w, h = im.size; s = size / min(w, h)
    im = im.resize((max(size, round(w*s)), max(size, round(h*s))), Image.Resampling.BICUBIC); w, h = im.size
    l, t = (w-size)//2, (h-size)//2
    x = np.asarray(im.crop((l, t, l+size, t+size)), np.float32) / 255
    return ((x - np.array(mean, np.float32)) / np.array(std, np.float32)).transpose(2, 0, 1)[None]
CM, CS = (0.48145466, 0.4578275, 0.40821073), (0.26862954, 0.26130258, 0.27577711)
S = lambda p: ort.InferenceSession(p, providers=["CPUExecutionProvider"])
n = lambda x: x / np.linalg.norm(x, axis=-1, keepdims=True)
def text(sess, tok, pad):
    tok.no_padding(); tok.enable_truncation(77); out = []
    for i in ids:
        t = tok.encode(caps[i].lower()).ids; full = t + [pad] * (77 - len(t)); f = {}
        for k in sess.get_inputs():
            v = full if "ids" in k.name else [1]*len(t) + [0]*(77-len(t))
            f[k.name] = np.array([v], np.int64 if "64" in k.type else np.int32)
        r = sess.run(None, f); out.append(next(y for y in r if y.ndim == 2)[0])
    return n(np.array(out))
def score(label, I, T):
    sim = T @ I.T; rank = (sim > np.diag(sim)[:, None]).sum(1)
    print(f"{label:34s} R@1={np.mean(rank<1):.3f} R@5={np.mean(rank<5):.3f} R@10={np.mean(rank<10):.3f}", flush=True)
tokL = Tokenizer.from_file("models/mc2s0_tokenizer.json")
v = S("models/mc2s0_vision_fp32.onnx"); T = text(S("models/mc2s0_text_int8.onnx"), tokL, 0)
for nm, m, s in (("no mean/std", (0,0,0), (1,1,1)), ("CLIP mean/std", CM, CS)):
    I = n(np.concatenate([v.run(None, {v.get_inputs()[0].name: prep(i, 256, m, s)})[0] for i in imgs])); score(f"MobileCLIP2-S0 256 {nm}", I, T)
    np.save(f"mc2_{nm.split()[0]}.npy", I)
t = S("models/tinyclip8m_uint8.onnx")
names = [o.name for o in t.get_outputs()]
def tiny(sess):
    I, Tt = [], []
    tokL.no_padding()
    for im, i in zip(imgs, ids):
        e = tokL.encode(caps[i].lower()).ids; e = e + [49407]*(77-len(e))
        r = dict(zip(names, sess.run(None, {"pixel_values": prep(im, 224, CM, CS), "input_ids": np.array([e], np.int64), "attention_mask": np.ones((1,77), np.int64)})))
        I.append(r["image_embeds"][0]); Tt.append(r["text_embeds"][0])
    return n(np.array(I)), n(np.array(Tt))
score("TinyCLIP-8M uint8 224", *tiny(t)); score("TinyCLIP-8M fp32 224", *tiny(S("models/tinyclip8m_fp32.onnx")))
vl = S("models/clipL_vision_uint8.onnx"); on = [o.name for o in vl.get_outputs()]
t0 = time.time(); I = n(np.concatenate([vl.run(["image_embeds"], {"pixel_values": prep(i, 224, CM, CS)})[0] for i in imgs]))
score("CLIP ViT-L/14 uint8 (Cloud Key test)", I, text(S("models/clipL_text_int8.onnx"), tokL, 49407))
