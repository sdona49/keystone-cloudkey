"""Plate finder on a public set: plateq.py N MODEL.onnx SIZE..."""
import io, json, sys, zipfile
import numpy as np, onnxruntime as ort
from PIL import Image
Z = zipfile.ZipFile("data/plates.zip"); J = json.loads(Z.read(next(n for n in Z.namelist() if n.endswith("json")))); f = {i["id"]: i["file_name"] for i in J["images"]}; T = {}
for a in J["annotations"]: x, y, w, h = a["bbox"]; T.setdefault(a["image_id"], []).append((x, y, x + w, y + h))
ids = sorted(T)[:int(sys.argv[1])]; path = {n.rsplit("/", 1)[-1]: n for n in Z.namelist()}
def iou(b, B): i = np.clip(np.minimum(b[2:4], B[:, 2:4]) - np.maximum(b[:2], B[:, :2]), 0, None).prod(1); return i / ((b[2:4] - b[:2]).prod() + (B[:, 2:4] - B[:, :2]).prod(1) - i + 1e-9)
o = ort.SessionOptions(); o.log_severity_level = 3; s = ort.InferenceSession(sys.argv[2], o); full = s.get_inputs()[0].shape[2]; full = full if isinstance(full, int) else 640
for size in map(int, sys.argv[3:]):  # a smaller picture inside the model's own size finds what the model at that size would
    hit = tot = wrong = 0
    for i in ids:
        im = Image.open(io.BytesIO(Z.read(path[f[i]]))).convert("RGB"); k = size / max(im.size); sm = im.resize((max(1, round(im.width * k)), max(1, round(im.height * k)))); x = np.full((full, full, 3), 114, "f4"); x[:sm.height, :sm.width] = np.asarray(sm)[:, :, ::-1]
        o = s.run(None, {s.get_inputs()[0].name: x.transpose(2, 0, 1)[None]})[0][0]; p = o[:, 4] * o[:, 5:].max(1); keep = []
        for j in np.argsort(-p)[:50]:
            if p[j] < .4: break
            b = np.array([o[j, 0] - o[j, 2] / 2, o[j, 1] - o[j, 3] / 2, o[j, 0] + o[j, 2] / 2, o[j, 1] + o[j, 3] / 2]) / k
            if not keep or iou(b, np.array(keep)).max() < .45: keep.append(b)
        g = np.array(T[i]); found = {int(iou(b, g).argmax()) for b in keep if iou(b, g).max() >= .4}; hit += len(found); tot += len(g); wrong += sum(iou(b, g).max() < .4 for b in keep)
    print(f"{sys.argv[2]} at {size}: found {100*hit/tot:.0f}% of {tot} plates, {wrong} wrong boxes in {len(ids)} photos", flush=True)
