"""Speech-to-text and one-sentence descriptions that fit on a Cloud Key.

Keystone can send both jobs to any OpenAI-style server. This one runs beside it, on 127.0.0.1:8099 only:
  POST /v1/audio/transcriptions   Silero VAD finds the speech, Parakeet 0.6B, Parakeet 110M or Moonshine tiny writes it down
                                  (English)
  POST /v1/chat/completions       GIT-base describes a close-up of the subject, where Protect saw it or YOLOX-nano finds it

Each model runs in a child process. The one for descriptions stays loaded. The one for speech starts on first use and ends
after IDLE seconds, which returns all its memory.
"""
import base64
import ctypes
import email
import email.policy
import io
import json
import mmap
import os
import re
import signal
import struct
import subprocess
import sys
import threading
import time
import wave
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

MODELS = os.environ.get("LOCAL_AI_MODELS", "/opt/local-ai/models")
PORT = int(os.environ.get("LOCAL_AI_PORT", "8099"))
IDLE = float(os.environ.get("LOCAL_AI_IDLE", "300"))
LIMIT = 80.0  # seconds one job may take; Keystone gives up after 90
BEGAN = time.monotonic()
HURRY = []  # filled while another job waits
MAX_BODY = 32 << 20

# ---------------------------------------------------------------- speech


def spelling(text):
    """Parakeet sometimes repeats a letter ("willll", "atttribute"). No English word has the same one three times."""
    return re.sub(r"([a-z])(?<!w)\1{2,}", r"\1\1", re.sub(r"([xjq])\1+", r"\1", text.strip()))


def session(path):
    """An ONNX model on all four cores. ck_ops.so holds this port's own faster operators, which the newer models need."""
    import onnxruntime as ort
    o = ort.SessionOptions()
    o.intra_op_num_threads, o.log_severity_level = 4, 3
    o.enable_cpu_mem_arena = False
    ops = os.path.join(os.path.dirname(path), "ck_ops.so")
    if os.path.exists(ops):
        o.register_custom_ops_library(ops)
    return ort.InferenceSession(path, o, providers=["CPUExecutionProvider"])


def not_in_memory(path):
    """How many bytes of a file still have to come from the slow flash (about 23 MB/s)."""
    with open(path, "rb") as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_COPY) as m:
        pages = (ctypes.c_ubyte * (-(-len(m) // mmap.PAGESIZE)))()
        first = ctypes.c_char.from_buffer(m)
        failed = ctypes.CDLL(None).mincore(ctypes.c_void_p(ctypes.addressof(first)), ctypes.c_size_t(len(m)), pages)
        del first
        return len(m) if failed else mmap.PAGESIZE * sum(1 for p in bytes(pages) if not p & 1)


def mel_filters(bins, fft=512, rate=16000):
    """librosa's "slaney" filters: evenly spaced below 1 kHz, logarithmic above, equal area."""
    import numpy as np
    low, high = 1000, 27 / np.log(6.4)
    edges = np.linspace(0, 15 + np.log(rate / 2 / low) * high, bins + 2)
    edges = np.where(edges < 15, edges * 200 / 3, low * np.exp((edges - 15) / high))
    f = np.linspace(0, rate / 2, fft // 2 + 1)
    up, down = (f - edges[:-2, None]) / np.diff(edges)[:-1, None], (edges[2:, None] - f) / np.diff(edges)[1:, None]
    return (np.maximum(0, np.minimum(up, down)) * (2 / (edges[2:] - edges[:-2]))[:, None]).astype("f4")


def mel(x, filters):
    """What NVIDIA's NeMo models hear: the loudness of each band every 10 ms, evened out per band."""
    import numpy as np
    window = np.zeros(512, "f4")
    window[56:456] = np.hanning(400)
    x = np.pad(np.concatenate([x[:1], x[1:] - .97 * x[:-1]]).astype("f4"), 256)
    frames = np.lib.stride_tricks.sliding_window_view(x, 512)[:max(1, (len(x) - 512) // 160) * 160:160]
    out = np.empty((len(filters), len(frames)), "f4")
    for i in range(0, len(frames), 256):  # in parts, to stay small in memory
        power = np.abs(np.fft.rfft(frames[i:i + 256] * window)) ** 2
        out[:, i:i + 256] = np.log(filters @ power.T.astype("f4") + 2.0 ** -24)
    return (out - out.mean(1, keepdims=True)) / (out.std(1, ddof=min(1, len(frames) - 1), keepdims=True) + 1e-5)


class Parakeet:
    """NVIDIA's Parakeet in the port's own format. With a decoder beside it, each step picks a word piece and how far to
    move on (TDT); without one, it picks one piece per 80 ms (CTC)."""

    def __init__(self, d):
        import numpy as np
        self.encoder = session(f"{d}/enc.onnx")
        self.filters = mel_filters(self.encoder.get_inputs()[0].shape[1])
        with open(f"{d}/tokens.txt", encoding="utf-8") as f:
            self.vocab = [line.rstrip("\n").rsplit(" ", 1)[0] for line in f]
        self.blank, self.decoder = len(self.vocab) - 1, None
        if os.path.exists(f"{d}/decoder.int8.onnx"):
            self.decoder, self.joiner = session(f"{d}/decoder.int8.onnx"), session(f"{d}/joiner.int8.onnx")
            self.state = [(i.name, np.zeros([n if isinstance(n, int) else 1 for n in i.shape], "f4")) for i in self.decoder.get_inputs()[2:]]

    def follow(self, token, state):
        import numpy as np
        a, b = (i.name for i in self.decoder.get_inputs()[:2])
        g, _, *new = self.decoder.run(None, {a: np.array([[token]], "i4"), b: np.array([1], "i4"), **state})
        return g, {name: v for (name, _), v in zip(self.state, new)}

    def tokens(self, h):
        import numpy as np
        if not self.decoder:
            best = h.argmax(1)
            return [t for i, t in enumerate(best) if t != self.blank and (not i or t != best[i - 1])]
        out, t, stuck, ahead = [], 0, 0, 8  # look at eight steps of 80 ms at once: most of them say "nothing yet"
        g, state = self.follow(self.blank, dict(self.state))
        a, b = (i.name for i in self.joiner.get_inputs())
        while t < len(h):
            part = h[t:t + ahead, :, None]
            scores = self.joiner.run(None, {a: part, b: np.repeat(g, len(part), 0)})[0].reshape(len(part), -1)
            start = t
            while t < start + len(part):
                row = scores[t - start]
                token, skip = int(row[:self.blank + 1].argmax()), int(row[self.blank + 1:].argmax())
                if token == self.blank:
                    t, stuck = t + max(1, skip), 0
                    continue
                out.append(token)
                stuck = 0 if skip else stuck + 1
                t += skip or stuck > 9
                g, state = self.follow(token, state)
                break
        return out

    def __call__(self, x):
        h = self.encoder.run(None, {"x": mel(x, self.filters)[None]})[0]
        return "".join(self.vocab[t] for t in self.tokens(h)).replace("\u2581", " ").strip()


class Speech:
    RATE = 16000
    # Seconds of work per second of talking on a Cloud Key, to start with. The large model writes down as much as time allows.
    LARGE, NORMAL = 1.7, 0.5
    JOIN = 1.0  # seconds
    HEAR = 0.25  # how sure the voice detector must be

    def __init__(self):
        import sherpa_onnx
        d = f"{MODELS}/speech"
        self.pace, self.models = [self.NORMAL, self.LARGE], [None, None]
        self.folders = [d if os.path.exists(f"{d}/enc.onnx") else None, f"{d}/large" if os.path.exists(f"{d}/large/enc.onnx") else None]
        if not self.folders[0]:
            asr = sherpa_onnx.OfflineRecognizer.from_moonshine_v2(
                encoder=f"{d}/encoder_model.ort", decoder=f"{d}/decoder_model_merged.ort", tokens=f"{d}/tokens.txt", num_threads=4)

            def write(x):
                s = asr.create_stream()
                s.accept_waveform(self.RATE, x)
                asr.decode_stream(s)
                return s.result.text
            self.models[0] = write
        c = sherpa_onnx.VadModelConfig()
        c.silero_vad.model = f"{d}/silero_vad.onnx"
        c.silero_vad.threshold, c.silero_vad.min_silence_duration = self.HEAR, 0.4
        c.silero_vad.min_speech_duration, c.silero_vad.max_speech_duration = 0.25, 12
        c.sample_rate = self.RATE
        self.vad = sherpa_onnx.VoiceActivityDetector(c, buffer_size_in_seconds=150)
        self.began = BEGAN  # the first clip also waits for the model to load

    @staticmethod
    def budget(clip):
        """Seconds for a clip of this length. Protect waits 120 s, and Keystone may already have let the clip wait for a
        description, for up to 75 s or 100 s less its length, without saying so."""
        return min(LIMIT - 15, max(37, clip + 12))

    def work(self, which, talk):
        """Seconds until this model has written down ``talk`` seconds, with loading."""
        load = 0 if self.models[which] or not talk else 3 + not_in_memory(f"{self.folders[which]}/enc.bin") / 20e6
        return load + talk * self.pace[which]

    def best(self, part, rest, left):
        """1, the large model, for this part (seconds) if the normal one can still finish the ``rest`` in the time ``left``.
        Also whether that model was loaded just now: its file is only read when it first runs."""
        which = int(bool(self.folders[1]) and not HURRY and self.work(1, part) + self.work(0, rest) < left)
        new = not self.models[which]
        if new:
            self.models[which] = Parakeet(self.folders[which])
        return which, new

    def run(self, wav, waited):
        import numpy as np
        began, self.began = (self.began or time.monotonic()) - waited, None
        with wave.open(io.BytesIO(wav)) as w:
            if w.getsampwidth() != 2 or w.getframerate() != self.RATE:
                raise ValueError("send 16 kHz 16-bit WAV")
            audio = np.frombuffer(w.readframes(w.getnframes()), "<i2").reshape(-1, w.getnchannels()).mean(1).astype("f4") / 32768
        # Cameras record people far away: bring quiet clips up, and leave near-silence alone.
        peak = float(np.percentile(np.abs(audio), 99.5)) if audio.size else 0
        if 0.002 < peak < 0.3:
            audio = np.clip(audio * min(20.0, 0.3 / peak), -1, 1)
        self.vad.reset()
        step, parts = 512, []
        for i in range(0, audio.size, step):
            self.vad.accept_waveform(audio[i:i + step])
        self.vad.flush()
        while not self.vad.empty():
            start, size = self.vad.front.start, len(self.vad.front.samples)
            self.vad.pop()
            if parts and start - sum(parts[-1]) < self.JOIN * self.RATE and start + size - parts[-1][0] <= 12 * self.RATE:
                start, size = parts[-1][0], start + size - parts[-1][0]  # a short pause: whole sentences come out better
                parts.pop()
            parts.append((start, size))
        longest = 15 * self.RATE  # the models take 16 s at once
        parts = [(start + i * size // n, size // n) for start, size in parts for n in [-(-size // longest)] for i in range(n)]
        # Halfway back to the usual pace: a hot or busy spell must not rule out the large model for good.
        self.pace = [(p + usual) / 2 for p, usual in zip(self.pace, (self.NORMAL, self.LARGE))]
        segments, large, total = [], 0, sum(size for _, size in parts)
        limit = self.budget(audio.size / self.RATE)
        for n, (start, size) in enumerate(parts):
            left = limit - (time.monotonic() - began)
            if left < 0:  # busy with something else: the first part is better than nothing
                print(f"speech: out of time, wrote down the first {start / self.RATE:.0f} s", file=sys.stderr, flush=True)
                break
            which, new = self.best(size / self.RATE + .4, sum(s / self.RATE + .4 for _, s in parts[n + 1:]), left)
            large += size * which
            a, b = max(0, start - 3200), min(audio.size, start + size + 3200)  # 0.2 s of context on each side
            t = time.monotonic()
            text = spelling(self.models[which](audio[a:b]))
            if size > 3 * self.RATE and not new:  # the pace depends on heat and on what else runs
                self.pace[which] = (self.pace[which] + (time.monotonic() - t) * self.RATE / size) / 2
            if re.search(r"\w", text):
                segments.append({"id": len(segments), "start": start / self.RATE, "end": min(audio.size, start + size) / self.RATE, "text": text})
        print(f"speech: {total / self.RATE:.0f} s of talking, {large / self.RATE:.0f} s of it by the large model, "
              f"at {self.pace[1]:.2f} and {self.pace[0]:.2f} s a second", file=sys.stderr, flush=True)
        return {"text": " ".join(s["text"] for s in segments), "segments": segments, "language": "english", "duration": audio.size / self.RATE}


# ---------------------------------------------------------------- descriptions

PEOPLE = {0}
VEHICLES = {1: "bicycle", 2: "car", 3: "motorcycle", 5: "bus", 7: "truck"}
ANIMALS = {14: "bird", 15: "cat", 16: "dog", 17: "horse", 18: "sheep", 19: "cow", 21: "bear"}
WORDS = {
    "person": "person people man men woman women boy boys girl girls child children kid kids baby "
              "skateboarder player players rider riders surfer skier snowboarder officer worker crowd group family couple",
    "vehicle": "car cars truck trucks van bus motorcycle bike bicycle scooter suv vehicle vehicles",
    "animal": "dog dogs cat cats bird birds horse horses cow cows sheep bear animal animals",
    "package": "package packages box boxes parcel parcels",
}
KIND = {w: kind for kind, words in WORDS.items() for w in words.split()}
STOP = set("a an the of on in at to with and or that is are was were it its his her their next near while up down over under into from by "
           "for some several two three four one very there this other each has have front back side top bottom down".split())
ONE_PERSON = re.compile(r"\b(?:a|an|the)\s+(?:(?:young|little|old|small)\s+)?(?:person|man|woman|boy|girl|child|kid)\b", re.I)
CAMERA_TALK = re.compile(r"^(?:a|an|the)\s+(?:[\w-]+\s+(?:and\s+[\w-]+\s+)?){0,3}?(?:photo|picture|image|photograph|view|shot)\s+(?:of|from)\s+", re.I)


def known_people(prompt):
    """Names Keystone recognized in this event. A name carried over from another camera is left out: it asks for a
    visual check that this model cannot make."""
    line = re.search(r"^Known people: (.+)\. Use the name naturally", prompt, re.M)
    if not line or "use ONLY if" in line.group(1) or "use this name ONLY if" in line.group(1):
        return []
    return [n.strip() for n in re.sub(r"\s*\([^)]*\)", "", line.group(1)).split(";") if n.strip()]


def seen_by_protect(prompt, size):
    """Protect's own boxes, which Keystone adds when vision.detector_boxes is on: (kind, score, x1, y1, x2, y2) in pixels."""
    line = re.search(r"Detector boxes: ([^\n]+?)\.(?:\s|$)", prompt)
    boxes = []
    for part in line.group(1).split(";") if line else ():
        kind, *numbers = part.split()
        x1, y1, x2, y2, score = map(float, numbers)
        boxes.append((kind, score / 100, x1 * size[0], y1 * size[1], x2 * size[0], y2 * size[1]))
    return boxes


def around(size, box, zoom, least):
    """Square of ``zoom`` times the box, at least ``least`` of the picture's short side, kept inside the picture."""
    x1, y1, x2, y2 = box
    side = min(max(zoom * max(x2 - x1, y2 - y1), least * min(size), 64), min(size))
    left = min(max(0, (x1 + x2 - side) / 2), size[0] - side)
    top = min(max(0, (y1 + y2 - side) / 2), size[1] - side)
    return tuple(round(v) for v in (left, top, left + side, top + side))


def names(caption, kind):
    return any(KIND.get(w) == kind for w in re.findall(r"[a-z]+", caption.lower()))


def best_caption(say, size, boxes):
    """Describe the main box, closer each time until the sentence names it. ``say(crop)`` gives (caption, sureness).

    On 149 COCO photos of people, sentences that name the person went from 83% to 93%, and with a small person from 62% to 92%.
    """
    people = [b for b in boxes if b[0] == "person" and b[1] >= 0.5]
    main = max(people or boxes, key=lambda b: b[1] * ((b[4] - b[2]) * (b[5] - b[3])) ** 0.25)
    tries, done = [], set()
    for zoom, least in ((3, 0.7), (2, 0.5), (1.3, 0.3))[:3 if people else 2]:
        crop = around(size, main[2:], zoom, least)
        if crop not in done:
            done.add(crop)
            tries.append(say(crop))
            if names(tries[-1][0], main[0]) and tries[-1][1] > -1.2:
                return tries[-1][0]
    if people:
        named = [t for t in tries if names(t[0], "person")]
        return max(named, key=lambda t: t[1])[0] if named else "a person is in view ."
    return max(tries, key=lambda t: t[1])[0]


def polish(caption, names=(), seen=()):
    """The model's lowercase words -> (sentence, tags, subjects). ``seen`` holds the detector's classes."""
    text = re.sub(r"\s*'\s*", "'", re.sub(r"\s+([.,])", r"\1", " ".join(caption.split()))).strip(" .")
    text = CAMERA_TALK.sub("", text)
    words = re.findall(r"[a-z]+", text.lower())
    subjects = list(dict.fromkeys([k for k in seen if k in WORDS] + [KIND[w] for w in words if w in KIND]))
    tags = list(dict.fromkeys(w for w in words if w not in STOP and len(w) > 2))[:10]
    people = [w for w in words if KIND.get(w) == "person"]
    if len(names) == 1 and len(people) == 1 and ONE_PERSON.search(text):
        text = ONE_PERSON.sub(lambda _: names[0], text, count=1)
    return text[:1].upper() + text[1:] + "." if text else "", tags, subjects


def close_up(size, boxes, wanted):
    """Square around the main subject (left, top, right, bottom) in pixels, or None for the whole picture.

    ``boxes`` are (kind, score, x1, y1, x2, y2). The describer sees 224 x 224 pixels, so a person across the yard is lost
    without this.
    """
    width, height = size
    picks = [b for b in boxes if b[0] == wanted] or [b for b in boxes if b[0] in ("person", "animal")] or list(boxes)
    if not picks:
        return None
    main = max(picks, key=lambda b: b[1] * ((b[4] - b[2]) * (b[5] - b[3])) ** 0.25)
    x1, y1, x2, y2 = main[2:]
    for _, _, a1, b1, a2, b2 in boxes:  # keep what the subject touches: the dog on the lead, the car being unloaded
        if min(x2, a2) - max(x1, a1) > 0 and min(y2, b2) - max(y1, b1) > 0 and (a2 - a1) * (b2 - b1) < 6 * (main[4] - main[2]) * (main[5] - main[3]):
            x1, y1, x2, y2 = min(x1, a1), min(y1, b1), max(x2, a2), max(y2, b2)
    side = max(3 * max(x2 - x1, y2 - y1), 0.7 * min(size), 224)  # tighter squares lost what the subject was doing
    if side >= min(size):
        if max(size) < 1.2 * min(size):
            return None
        side = min(size)
    if x2 - x1 > 1.15 * side:  # wider than any square: a truck filling the view
        return None
    left = min(max(0, (x1 + x2 - side) / 2), width - side)
    top = min(max(0, (y1 + y2 - side) / 2), height - side)
    return tuple(round(v) for v in (left, top, left + side, top + side))


class Describe:
    MEAN, STD = (.48145466, .4578275, .40821073), (.26862954, .26130258, .27577711)

    def __init__(self):
        d = f"{MODELS}/describe"
        self.fast = os.path.exists(f"{d}/look.onnx")  # in the port's own format
        self.finder, self.look, self.say = (session(f"{d}/{name}.onnx") for name in ("yolox_nano", "look" if self.fast else "look224", "say"))
        with open(f"{d}/vocab.txt", encoding="utf-8") as f:
            self.vocab = f.read().split("\n")

    def find(self, img):
        """YOLOX-nano boxes as (kind, score, x1, y1, x2, y2) in the picture's own pixels."""
        import numpy as np
        size = 416
        scale = size / max(img.size)
        small = img.resize((max(1, round(img.width * scale)), max(1, round(img.height * scale))))
        x = np.full((size, size, 3), 114, "f4")
        x[:small.height, :small.width] = np.asarray(small)[:, :, ::-1]
        out = self.finder.run(None, {self.finder.get_inputs()[0].name: x.transpose(2, 0, 1)[None]})[0][0]
        grid = np.concatenate([np.stack(np.meshgrid(np.arange(size // s), np.arange(size // s)), -1).reshape(-1, 2) for s in (8, 16, 32)])
        stride = np.concatenate([np.full((size // s) ** 2, s) for s in (8, 16, 32)])[:, None]
        score = out[:, 4:5] * out[:, 5:]
        cls, best = score.argmax(1), score.max(1)
        keep = [i for i in np.argsort(-best)[:60] if best[i] >= 0.3 and (cls[i] in PEOPLE or cls[i] in VEHICLES or cls[i] in ANIMALS)]
        boxes = []
        for i in keep:
            cx, cy = (out[i, :2] + grid[i]) * stride[i] / scale
            w, h = np.exp(out[i, 2:4]) * stride[i] / scale
            b = (max(0, cx - w / 2), max(0, cy - h / 2), min(img.width, cx + w / 2), min(img.height, cy + h / 2))
            kind = "person" if cls[i] in PEOPLE else "vehicle" if cls[i] in VEHICLES else "animal"

            def overlap(o):
                inter = max(0, min(b[2], o[4]) - max(b[0], o[2])) * max(0, min(b[3], o[5]) - max(b[1], o[3]))
                return inter / ((b[2] - b[0]) * (b[3] - b[1]) + (o[4] - o[2]) * (o[5] - o[3]) - inter + 1e-6)
            if b[2] > b[0] and b[3] > b[1] and all(o[0] != kind or overlap(o) < 0.45 for o in boxes):
                boxes.append((kind, float(best[i]), *map(float, b)))
        return boxes

    def caption(self, img, words=24):
        """(words, sureness): the average log-probability of the chosen words, from about -0.4 (sure) to -1.5 (guessing)."""
        import numpy as np
        x = np.asarray(img.resize((224, 224), 3), "f4") / 255
        x = ((x - np.array(self.MEAN, "f4")) / np.array(self.STD, "f4")).transpose(2, 0, 1)[None]
        k, v = self.look.run(None, {"image": x})
        ids, sure = [101], []
        while len(ids) < words:
            tok, pos = np.array([ids[-1]], "i8"), np.array([len(ids) - 1], "i8")
            logits, k, v = self.say.run(None, {"tok": tok if self.fast else tok[None], "pos": pos if self.fast else pos[None], "k": k, "v": v})
            logits = np.ravel(logits).astype("f8")
            ids.append(int(logits.argmax()))
            sure.append(-np.log(np.exp(logits - logits.max()).sum()))
            if ids[-1] == 102 or ids[-4:-2] == ids[-2:]:  # the end, or stuck repeating itself
                break
        out = ""
        for i in ids[1:]:
            if i != 102:
                w = self.vocab[i]
                out += w[2:] if w.startswith("##") else " " + w
        return out, float(np.mean(sure))

    def run(self, body, waited):
        from PIL import Image
        text, pictures = "", []
        for message in json.loads(body)["messages"]:
            if message.get("role") != "user":
                continue
            content = message["content"] if isinstance(message["content"], list) else [{"type": "text", "text": message["content"]}]
            for part in content:
                if part["type"] == "text":
                    text += part["text"] + "\n"
                else:
                    pictures.append(part["image_url"]["url"].split(",", 1)[1])
        if not pictures:
            raise ValueError("no picture")
        img = Image.open(io.BytesIO(base64.b64decode(pictures[-1]))).convert("RGB")
        zoomed = "close-ups in order" in text  # Keystone's own animal close-up, last in line
        if zoomed and img.width > 2.4 * img.height:
            img = img.crop((img.width - min(448, img.width // 2), 0, img.width, img.height))
        wanted = "animal" if "subject: animal" in text else "person" if "possible person" in text else ""
        boxes = [] if zoomed else seen_by_protect(text, img.size)
        if boxes:
            caption = best_caption(lambda crop: self.caption(img.crop(crop)), img.size, boxes)
            inside = [b for b in boxes if b[0] == "person" or names(caption, b[0])]  # Protect takes some toys for animals
        else:
            boxes = self.find(img)
            crop = None if zoomed else close_up(img.size, boxes, wanted)
            inside = [b for b in boxes if not crop or (crop[0] <= (b[2] + b[4]) / 2 <= crop[2] and crop[1] <= (b[3] + b[5]) / 2 <= crop[3])]
            caption = self.caption(img.crop(crop) if crop else img)[0]
        sentence, tags, subjects = polish(caption, known_people(text), [b[0] for b in inside])
        if not sentence:
            raise ValueError("the model had nothing to say")
        answer = {"description": sentence, "tags": tags, "subjects": subjects}
        return {"object": "chat.completion", "model": "git-base-coco", "choices": [
            {"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": json.dumps(answer)}}]}


# ---------------------------------------------------------------- one child process per model

def receive(stream, size):
    """``size`` bytes from a pipe or connection, into memory that is already in use.

    A Cloud Key's old kernel crashed once, copying into a page that a process had asked for and not yet touched. That was
    most likely while a new clip arrived.
    """
    data = bytearray(size)
    data[::mmap.PAGESIZE] = b"\1" * len(range(0, size, mmap.PAGESIZE))
    left = memoryview(data)
    while left:
        n = stream.readinto(left[:1 << 16])
        if not n:
            raise EOFError("the sender stopped early")
        left = left[n:]
    return data


JOBS = {"speech": Speech, "describe": Describe}
HEAD = struct.Struct("<If?3x")  # bytes that follow, seconds already waited, whether another job waits


def child(name):
    out, sys.stdout = os.fdopen(os.dup(1), "wb"), sys.stderr
    os.dup2(2, 1)  # a library that prints must not break the answers
    signal.signal(signal.SIGUSR1, lambda *_: HURRY.append(1))
    model = JOBS[name]()
    while head := sys.stdin.buffer.read(HEAD.size):
        size, waited, hurry = HEAD.unpack(head)
        body = receive(sys.stdin.buffer, size)
        HURRY[:] = [1] * hurry
        try:
            answer = {"ok": model.run(body, waited)}
        except Exception as e:  # noqa: BLE001 - report it and stay ready for the next job
            answer = {"error": f"{type(e).__name__}: {e}"[:300]}
        data = json.dumps(answer).encode()
        out.write(struct.pack("<I", len(data)) + data)
        out.flush()


class Worker:
    busy = threading.Lock()  # one job at a time: each already uses every core
    count, waiting, running = threading.Lock(), 0, None

    def __init__(self, name):
        self.name, self.proc, self.used = name, None, 0.0

    def stop(self):
        if self.proc:
            self.proc.kill()
            self.proc.wait()
            self.proc.stdin.close()
            self.proc.stdout.close()
            self.proc = None

    def start(self):
        if self.proc is None or self.proc.poll() is not None:
            self.stop()
            self.proc = subprocess.Popen([sys.executable, os.path.abspath(__file__), self.name], stdin=subprocess.PIPE, stdout=subprocess.PIPE)
        return self.proc

    def ask(self, body):
        asked = time.monotonic()
        with Worker.count:
            Worker.waiting += 1
            if Worker.running:
                Worker.running.send_signal(signal.SIGUSR1)  # finish soon
        with Worker.busy:
            started = time.monotonic()
            proc = self.start()
            alarm = threading.Timer(max(10, LIMIT - (started - asked)), proc.kill)
            alarm.start()
            with Worker.count:
                Worker.waiting -= 1
                Worker.running, hurry = proc, Worker.waiting > 0
            try:
                proc.stdin.write(HEAD.pack(len(body), started - asked, hurry) + body)
                proc.stdin.flush()
                head = proc.stdout.read(4)
                if len(head) < 4:
                    raise RuntimeError("the model process ended or took too long")
                answer = json.loads(proc.stdout.read(struct.unpack("<I", head)[0]))
            except (OSError, RuntimeError):
                self.stop()
                raise
            finally:
                with Worker.count:
                    Worker.running = None
                alarm.cancel()
                self.used = time.monotonic()
        # Times only: what was said or seen belongs in Protect, not in the system log.
        print(f"{self.name}: {'failed: ' + answer['error'] if 'error' in answer else 'done'} in {time.monotonic() - started:.1f} s", file=sys.stderr, flush=True)
        if "error" in answer:
            raise RuntimeError(answer["error"])
        return answer["ok"]


WORKERS = {name: Worker(name) for name in JOBS}


def read_ahead(path):
    """Keep the large model's file in memory that nothing else uses. The system can take it back at any time. From the slow
    flash the model loads in half a minute, and a clip has little more than one."""
    with open("/proc/meminfo", encoding="ascii") as f:
        free = int(re.search(r"MemFree:\s+(\d+)", f.read()).group(1)) << 10
    if 1 << 20 < not_in_memory(path) < free - (50 << 20):
        with open(path, "rb") as f:
            at = 0
            while at < os.fstat(f.fileno()).st_size and not Worker.busy.locked():
                os.posix_fadvise(f.fileno(), at, 1 << 22, os.POSIX_FADV_WILLNEED)
                at += 1 << 22
                time.sleep(0.2)


def tidy():
    large = f"{MODELS}/speech/large/enc.bin"
    if os.path.exists(f"{MODELS}/describe"):
        with Worker.busy:  # it stays loaded: an AI Summary asked for by hand has 15 s, and loading would take most of them
            WORKERS["describe"].start()
    while True:
        time.sleep(min(30, IDLE))
        with Worker.busy:
            if WORKERS["speech"].proc and time.monotonic() - WORKERS["speech"].used > IDLE:
                WORKERS["speech"].stop()
        if os.path.exists(large):
            read_ahead(large)


def form_file(kind, body):
    """The "file" part of a multipart form."""
    msg = email.message_from_bytes(b"Content-Type: " + kind.encode("latin-1") + b"\r\n\r\n" + body, policy=email.policy.HTTP)
    for part in msg.iter_parts():
        if part.get_param("name", header="content-disposition") == "file":
            return part.get_payload(decode=True)
    raise ValueError("no file in the form")


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *_):
        pass

    def reply(self, status, value):
        data = json.dumps(value).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        if status >= 400:
            self.send_header("Connection", "close")
            self.close_connection = True
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        self.reply(200, {"status": "ok", "running": [n for n, w in WORKERS.items() if w.proc]}) if self.path == "/health" else self.reply(404, {"error": "not found"})

    def do_POST(self):
        name = {"/v1/audio/transcriptions": "speech", "/v1/chat/completions": "describe"}.get(self.path)
        size = int(self.headers.get("Content-Length") or 0)
        if not name or not 0 < size <= MAX_BODY:
            return self.reply(413 if name else 404, {"error": "not found or too large"})
        try:
            body = bytes(receive(self.rfile, size))
            answer = 200, WORKERS[name].ask(form_file(self.headers["Content-Type"], body) if name == "speech" else body)
        except (OSError, EOFError, ValueError, RuntimeError, KeyError) as e:
            answer = 500, {"error": str(e)[:300]}
        try:
            self.reply(*answer)
        except OSError:
            print(f"{name}: Keystone stopped waiting for this one", file=sys.stderr)


def check():
    assert polish("a man walking down a street with a dog .", ["Sam"], ["person", "animal"]) == (
        "Sam walking down a street with a dog.", ["man", "walking", "street", "dog"], ["person", "animal"])
    assert polish("two men standing next to a white truck .", ["Sam"])[0] == "Two men standing next to a white truck."
    assert polish("a black and white photo of a person ' s bike .")[0] == "A person's bike."
    assert polish(" . ") == ("", [], [])
    assert spelling(" It willll get the atttribute, www. ") == "It will get the attribute, www."
    assert all(min(75, 100 - clip) + Speech.budget(clip) <= 112 for clip in range(1, 101))
    line = "Known people: %s. Use the name naturally as the subject"
    assert known_people(line % "Sam (identified by face recognition); Ann Lee (identified by UniFi Protect)") == ["Sam", "Ann Lee"]
    assert known_people(line % "Sam (identified on Gate 20s earlier; use ONLY if the vehicle here is visually consistent)") == []
    assert known_people("Known vehicles: Ute (plate ABC). Use the label") == []
    assert close_up((960, 540), [], "person") is None
    assert close_up((960, 540), [("vehicle", .9, 20, 50, 940, 520)], "") is None
    left, top, right, bottom = close_up((960, 540), [("person", .7, 900, 480, 950, 540), ("vehicle", .9, 0, 0, 300, 200)], "person")
    assert right == 960 and bottom == 540 and right - left == bottom - top == 378
    boxes = seen_by_protect("x\nContext: Hi. Detector boxes: person 0.000 0.250 0.200 1.000 95; animal 0.5 0.8 0.7 1 77.\nmore", (1000, 500))
    assert boxes == [("person", .95, 0, 125, 200, 500), ("animal", .77, 500, 400, 700, 500)] and seen_by_protect("no boxes", (9, 9)) == []
    asked = []
    say = lambda crop: asked.append(crop) or [("a dog on a bed .", -.5), ("a man by a bed .", -.9)][len(asked) - 1]  # noqa: E731
    assert best_caption(say, (1000, 500), boxes) == "a man by a bed ." and len(asked) == 2 and asked[0][0] == 0
    assert best_caption(lambda _: ("a dog on a bed .", -.5), (1000, 500), boxes) == "a person is in view ."
    assert best_caption(lambda _: ("a room .", -.5), (1000, 500), boxes[1:]) == "a room ."
    assert form_file("multipart/form-data; boundary=x", b'--x\r\nContent-Disposition: form-data; name="file"; filename="a"\r\n'
                     b"Content-Type: audio/wav\r\n\r\n\x00\r\n\xff\r\n--x--\r\n") == b"\x00\r\n\xff"
    print("local_ai.py: checks passed")


if __name__ == "__main__":
    if sys.argv[1:] == ["--check"]:
        check()
    elif len(sys.argv) > 1:
        child(sys.argv[1])
    else:
        signal.signal(signal.SIGUSR1, signal.SIG_IGN)  # a new child process inherits this until it can take it
        threading.Thread(target=tidy, daemon=True).start()
        ThreadingHTTPServer(("127.0.0.1", PORT), Handler).serve_forever()
