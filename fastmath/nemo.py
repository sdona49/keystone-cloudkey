"""Speech-to-text with NVIDIA's NeMo models on plain ONNX Runtime: the same sound features as NeMo, greedy decoding."""
import numpy as np


def mel_filters(bins=80, fft=512, rate=16000):
    """librosa's "slaney" filters: evenly spaced below 1 kHz, logarithmic above, equal area."""
    def to_mel(f):
        return np.where(f < 1000, f * 3 / 200, 15 + np.log(np.maximum(f, 1e-9) / 1000) * 27 / np.log(6.4))

    def to_hz(m):
        return np.where(m < 15, m * 200 / 3, 1000 * np.exp((m - 15) * np.log(6.4) / 27))
    edges = to_hz(np.linspace(0, float(to_mel(np.array(rate / 2.0))), bins + 2))
    f = np.linspace(0, rate / 2, fft // 2 + 1)
    up, down = (f - edges[:-2, None]) / np.diff(edges)[:-1, None], (edges[2:, None] - f) / np.diff(edges)[1:, None]
    return (np.maximum(0, np.minimum(up, down)) * (2 / (edges[2:] - edges[:-2]))[:, None]).astype("f4")


class Features:
    def __init__(self, bins=80):
        self.mel = mel_filters(bins)
        self.window = np.zeros(512, "f4")
        self.window[56:456] = np.hanning(400)

    def __call__(self, x):
        x = np.concatenate([x[:1], x[1:] - .97 * x[:-1]]).astype("f4")
        x = np.pad(x, 256)
        frames = np.lib.stride_tricks.sliding_window_view(x, 512)[::160]
        out = np.empty((self.mel.shape[0], len(frames)), "f4")
        for i in range(0, len(frames), 256):  # in parts, to stay small in memory
            power = np.abs(np.fft.rfft(frames[i:i + 256] * self.window)) ** 2
            out[:, i:i + 256] = np.log(self.mel @ power.T.astype("f4") + 2.0 ** -24)
        out = out[:, :max(1, (len(x) - 512) // 160)]
        return (out - out.mean(1, keepdims=True)) / (out.std(1, ddof=1 if out.shape[1] > 1 else 0, keepdims=True) + 1e-5)


def tokens(path):
    with open(path, encoding="utf-8") as f:
        return [line.rstrip("\n").rsplit(" ", 1)[0] for line in f]


def words(pieces):
    return "".join(pieces).replace("\u2581", " ").strip()


class Ctc:
    def __init__(self, session, vocab, bins=80):
        self.run_, self.vocab, self.features = session, vocab, Features(bins)

    def __call__(self, x):
        f = self.features(x)[None]
        names = [i.name for i in self.run_.get_inputs()]
        best = self.run_.run(None, dict(zip(names, (f, np.array([f.shape[2]], "i8")))))[0]
        best = best.reshape(-1, best.shape[-1]).argmax(1)
        blank = len(self.vocab) - 1
        return words(self.vocab[t] for i, t in enumerate(best) if t != blank and (not i or t != best[i - 1]))


class Transducer:
    """Parakeet TDT: each step picks a word piece and how far to move on."""

    def __init__(self, encoder, decoder, joiner, vocab, bins=128):
        self.enc, self.dec, self.join, self.vocab, self.features = encoder, decoder, joiner, vocab, Features(bins)
        self.states = [(i.name, [d if isinstance(d, int) else 1 for d in i.shape]) for i in decoder.get_inputs()[2:]]

    def predict(self, token, state):
        i = self.dec.get_inputs()
        r = self.dec.run(None, {i[0].name: np.array([[token]], "i4"), i[1].name: np.array([1], "i4"), **state})
        return r[0], {n: v for (n, _), v in zip(self.states, r[2:])}

    def __call__(self, x):
        f = self.features(x)[None]
        n = [i.name for i in self.enc.get_inputs()]
        h = self.enc.run(None, dict(zip(n, (f, np.array([f.shape[2]], "i8")))))[0]
        h = np.ascontiguousarray(h.T)[None] if h.ndim == 2 else h  # conformer.py's graph gives [steps, width]
        blank, t, out, stuck = len(self.vocab) - 1, 0, [], 0
        g, state = self.predict(blank, {k: np.zeros(s, "f4") for k, s in self.states})
        j = [i.name for i in self.join.get_inputs()]
        while t < h.shape[2]:
            logits = self.join.run(None, {j[0]: h[:, :, t:t + 1], j[1]: g})[0].reshape(-1)
            token, skip = int(logits[:blank + 1].argmax()), int(logits[blank + 1:].argmax()) if len(logits) > blank + 1 else 0
            if token != blank:
                out.append(self.vocab[token])
                g, state = self.predict(token, state)
                stuck += 1
            if token == blank or skip or stuck > 9:
                t, stuck = t + max(1, skip), 0
        return words(out)
