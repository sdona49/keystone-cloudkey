"""Face detectors on WIDER FACE val: faceq.py N MODEL.onnx@SIZE...  Share of faces found at one false alarm per 10 photos."""
import io, random, sys, zipfile
import numpy as np, onnxruntime as ort
from PIL import Image
Z = zipfile.ZipFile("data/WIDER_val.zip"); G = zipfile.ZipFile("data/wider_split.zip"); lines = G.read("wider_face_split/wider_face_val_bbx_gt.txt").decode().split("\n"); T = {}; i = 0
while i < len(lines) - 1:
    f, n = lines[i], int(lines[i + 1]); T[f] = [list(map(int, l.split())) for l in lines[i + 2:i + 2 + max(1, n)]]; i += 2 + max(1, n)
names = sorted(f for f in T if 1 <= len(T[f]) <= 12); random.Random(3).shuffle(names); names = names[:int(sys.argv[1])]
def iou(b, B): i = np.clip(np.minimum(b[2:4], B[:, 2:4]) - np.maximum(b[:2], B[:, :2]), 0, None).prod(1); return i / ((b[2:4] - b[:2]).prod() + (B[:, 2:4] - B[:, :2]).prod(1) - i + 1e-9)
def detect(s, im, size):
    k = size / max(im.size); sm = im.resize((max(1, round(im.width * k)), max(1, round(im.height * k)))); x = np.zeros((size, size, 3), "f4"); x[:sm.height, :sm.width] = np.asarray(sm); x = (x - 127.5) / 128
    o = [y.reshape(-1, y.shape[-1]) for y in s.run(None, {s.get_inputs()[0].name: x.transpose(2, 0, 1)[None].astype("f4")})]; r = []
    for j, z in enumerate((8, 16, 32)):
        c = np.stack(np.meshgrid(np.arange(size // z), np.arange(size // z)), -1).reshape(-1, 2).repeat(2, 0) * z; p, b = o[j][:, 0], o[j + 3] * z
        for i in np.flatnonzero(p > .1): r.append((c[i, 0] - b[i, 0], c[i, 1] - b[i, 1], c[i, 0] + b[i, 2], c[i, 1] + b[i, 3], p[i]))
    r.sort(key=lambda d: -d[4]); out = []
    for d in r:
        if not out or iou(np.array(d), np.array(out)).max() < .4: out.append(d)
    return np.array(out).reshape(-1, 5) / np.array([k, k, k, k, 1])
for spec in sys.argv[2:]:
    f, size = spec.split("@"); s = ort.InferenceSession(f); rows = []; H = []
    for n in names:
        im = Image.open(io.BytesIO(Z.read("WIDER_val/images/" + n))).convert("RGB"); k = 1920 / max(im.size); g = np.array([[a[0], a[1], a[0] + a[2], a[1] + a[3]] for a in T[n]], "f4"); skip = np.array([a[7] == 1 or a[3] < 10 for a in T[n]]); used = set()
        for d in detect(s, im, int(size)):
            o = iou(d, g); j = int(o.argmax()); ok = o[j] >= .5
            if ok and (skip[j] or j in used): continue
            if ok: used.add(j)
            rows.append((d[4], ok, (g[j, 3] - g[j, 1]) / max(im.size) if ok else 0))
        H += [(g[j, 3] - g[j, 1]) / max(im.size) for j in range(len(g)) if not skip[j]]
    rows.sort(reverse=True); H = np.array(H); fp = np.cumsum([not r[1] for r in rows]); cut = next((i for i, v in enumerate(fp) if v > len(names) / 10), len(rows)); hit = np.array([r[2] for r in rows[:cut] if r[1]])
    print(f"{spec}: " + ", ".join(f"{a}: {100*((hit>=lo)&(hit<hi)).sum()/max(1,((H>=lo)&(H<hi)).sum()):.0f}% of {((H>=lo)&(H<hi)).sum()}" for a, lo, hi in (("all", 0, 9), ("large, over a tenth of the picture", .1, 9), ("medium, 4 to 10%", .04, .1), ("small, under 4%", 0, .04))) + f"  (score over {rows[min(cut,len(rows)-1)][0]:.2f})", flush=True)
