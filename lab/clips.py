"""On the VM: word errors of the whole speech path on one-minute clips put together from AMI table-microphone sentences: clips.py N DIR HEAR..."""
import io, os, sys, wave; sys.path[:0] = ["r2/deploy/bin", "."]
import numpy as np, random
os.environ["LOCAL_AI_MODELS"] = sys.argv[2]
import local_ai as L
from asr import load, N, dist
L.LIMIT = 1e9; L.not_in_memory = lambda p: 0
s = load("data/sdm.parquet", 600); clips, x, ref = [], [], []; g = random.Random(0)
for a, r in s:
    x += [np.asarray(a, "f4"), np.zeros(int(16000 * g.choice((.3, .5, .8, 1.5, 3))), "f4") + np.random.default_rng(0).normal(0, 3e-4)]; ref.append(r)
    if sum(map(len, x)) > 50 * 16000: clips.append((np.concatenate(x)[:16000 * 70], " ".join(ref))); x, ref = [], []
clips = clips[:int(sys.argv[1])]; for j in map(float, sys.argv[3:]):
    L.Speech.HEAR = j; m = L.Speech(); m.began = None; e = w = 0
    for a, r in clips:
        b = io.BytesIO(); f = wave.open(b, "wb"); f.setparams((1, 2, 16000, 0, "NONE", "")); f.writeframes((np.clip(a, -1, 1) * 32767).astype("<i2").tobytes()); f.close()
        h = N(m.run(b.getvalue(), 0)["text"]).split(); q = N(r).split(); e += dist(q, h); w += len(q)
    print(f"{sys.argv[2]} hear {j}: {100*e/w:.1f}% of {w} words wrong, {len(clips)} clips", flush=True)
