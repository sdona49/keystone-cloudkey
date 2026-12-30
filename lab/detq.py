"""Detectors on COCO val2017, only people, vehicles and animals: detq.py N MODEL.onnx...  Average precision at IoU 0.5, and people found at 0.35 confidence."""
import json, random, sys
import numpy as np, onnxruntime as ort
from PIL import Image
KIND = {1: 0, 2: 1, 3: 1, 4: 1, 6: 1, 8: 1, 16: 2, 17: 2, 18: 2, 19: 2, 20: 2, 21: 2, 22: 2, 23: 2, 24: 2, 25: 2}
CAT = [1,2,3,4,5,6,7,8,9,10,11,13,14,15,16,17,18,19,20,21,22,23,24,25,27,28,31,32,33,34,35,36,37,38,39,40,41,42,43,44,46,47,48,49,50,51,52,53,54,55,56,57,58,59,60,61,62,63,64,65,67,70,72,73,74,75,76,77,78,79,80,81,82,84,85,86,87,88,89,90]
I = json.load(open("data/annotations/instances_val2017.json")); truth = {}
for a in I["annotations"]:
    if a["category_id"] in KIND and not a["iscrowd"]: x, y, w, h = a["bbox"]; truth.setdefault(a["image_id"], []).append((KIND[a["category_id"]], x, y, x + w, y + h, a["area"]))
ids = sorted(i["id"] for i in I["images"]); random.Random(2).shuffle(ids); ids = ids[:int(sys.argv[1])]
def iou(b, B): i = np.clip(np.minimum(b[2:4], B[:, 2:4]) - np.maximum(b[:2], B[:, :2]), 0, None).prod(1); return i / ((b[2:4] - b[:2]).prod() + (B[:, 2:4] - B[:, :2]).prod(1) - i + 1e-9)
def run(s, im):
    n = s.get_inputs(); size = n[0].shape[2]; W, H = im.size
    if len(n) == 2:  # DEIM: stretched, RGB 0..1, ImageNet mean
        x = np.asarray(im.resize((size, size)), "f4") / 255
        if "dinov3" in s.path: x = (x - (.485, .456, .406)) / (.229, .224, .225)
        l, b, c = s.run(None, {n[0].name: x.transpose(2, 0, 1)[None].astype("f4"), n[1].name: np.array([[W, H]], "i8")})
        return [(KIND[CAT[int(k)]], *map(float, q), float(p)) for k, q, p in zip(l[0], b[0], c[0]) if p > .02 and CAT[int(k)] in KIND]
    k = size / max(W, H); sm = im.resize((max(1, round(W * k)), max(1, round(H * k)))); x = np.full((size, size, 3), 114, "f4"); x[:sm.height, :sm.width] = np.asarray(sm)[:, :, ::-1]
    o = s.run(None, {n[0].name: x.transpose(2, 0, 1)[None]})[0][0]
    g = np.concatenate([np.stack(np.meshgrid(np.arange(size // z), np.arange(size // z)), -1).reshape(-1, 2) for z in (8, 16, 32)]); st = np.concatenate([np.full((size // z) ** 2, z) for z in (8, 16, 32)])[:, None]
    p = o[:, 4:5] * o[:, 5:]; c, q = p.argmax(1), p.max(1); out = []
    for i in np.argsort(-q)[:300]:
        if q[i] < .02: break
        if CAT[c[i]] not in KIND: continue
        xy, wh = (o[i, :2] + g[i]) * st[i] / k, np.exp(o[i, 2:4]) * st[i] / k; b = np.concatenate([xy - wh / 2, xy + wh / 2])
        same = [r for r in out if r[0] == KIND[CAT[c[i]]]]
        if not same or iou(b, np.array([r[1:5] for r in same])).max() < .6: out.append((KIND[CAT[c[i]]], *map(float, b), float(q[i])))
    return out
for f in sys.argv[2:]:
    s = ort.InferenceSession(f); s.path = f; D = {i: run(s, Image.open(f"data/val2017/{i:012d}.jpg").convert("RGB")) for i in ids}; res = []
    for kind in range(3):
        rows, total, small, sf = [], 0, 0, 0
        for i in ids:
            g = np.array([t[1:6] for t in truth.get(i, []) if t[0] == kind]).reshape(-1, 5); total += len(g); used = set()
            for d in sorted((d for d in D[i] if d[0] == kind), key=lambda d: -d[5]):
                o = iou(np.array(d[1:5]), g) if len(g) else np.zeros(0); j = int(o.argmax()) if len(o) else -1; ok = j >= 0 and o[j] >= .5 and j not in used
                if ok: used.add(j)
                rows.append((d[5], ok))
        rows.sort(reverse=True); tp = np.cumsum([r[1] for r in rows]); pr = tp / np.arange(1, len(rows) + 1); rc = tp / max(1, total); pr = np.maximum.accumulate(pr[::-1])[::-1]
        res.append(np.mean([pr[rc >= t].max() if (rc >= t).any() else 0 for t in np.linspace(0, 1, 101)]))
    n = s.get_inputs()[0].shape[2]; print(f"{f} at {n}: AP50 people {100*res[0]:.0f}, vehicles {100*res[1]:.0f}, animals {100*res[2]:.0f}", flush=True)
