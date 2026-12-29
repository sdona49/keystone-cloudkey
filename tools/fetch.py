"""Download every candidate model and verify its pinned SHA-256."""
import hashlib, io, sys, urllib.request, zipfile
from pathlib import Path

sys.path[:0] = [str(Path("../keystone-src/src").resolve()), str(Path("../keystone-src/packages/keystone-perception/src").resolve())]
OUT = Path("models"); OUT.mkdir(exist_ok=True)
HF = "https://huggingface.co/{}/resolve/{}/{}"
CLIP = ("Xenova/clip-vit-large-patch14", "c307790166907339eed5a9a53a249af534102536")
MC2 = ("felixhrdyn/mobileclip2-s0-onnx", "99ca0cde6c76c0c56fcfeace07eb3a340ba17fc0")
TINY = ("onnx-community/TinyCLIP-ViT-8M-16-Text-3M-YFCC15M-ONNX", "9463a9c508a344c837ffefe9d724f3827bf2dc79")
YOLOX = "https://github.com/Megvii-BaseDetection/YOLOX/releases/download/0.1.1rc0/"
src = Path("../keystone-src")

def pin(name, file):
    """Read a SHA-256 pin next to `name` in a Keystone source file."""
    import re
    text = (src / file).read_text()
    m = re.search(re.escape(name) + r'"\s*[:,][^"]{0,40}"([0-9a-f]{64})"', text)
    return m.group(1)

ITEMS = {
    "clipL_vision_uint8.onnx": (HF.format(*CLIP, "onnx/vision_model_uint8.onnx"), "1bffe274bab282da1c079be283a63a065abaaa94dcf44516029c46dbd98ecf8a"),
    "clipL_text_int8.onnx": (HF.format(*CLIP, "onnx/text_model_int8.onnx"), "10b25d20d2649b01f9cf244c741849c7d72fb15b9fe1ff594c11bbb78b1e18dc"),
    "mc2s0_vision_fp32.onnx": (HF.format(*MC2, "vision_model.onnx"), "13d20ebfa8a8f63890eb2727fe4dc63009ff970f43e0f7d9d2ed999659f70c8a"),
    "mc2s0_text_int8.onnx": (HF.format(*MC2, "text_model_quantized.onnx"), "4eac03c0dde9e1ed782b91ce9e50f2819e1f062eed0f19b9d4ca72154026cfee"),
    "mc2s0_tokenizer.json": (HF.format(*MC2, "tokenizer.json"), None),
    "tinyclip8m_fp32.onnx": (HF.format(*TINY, "onnx/model.onnx"), "31d28cb07209533d10fc4fef73ac324ce17de6741a2372e7e1531a4ac8fdaeb2"),
    "tinyclip8m_uint8.onnx": (HF.format(*TINY, "onnx/model_uint8.onnx"), "10921310ddef06557ec1598d1260470a0a4db53f70ffe0deb60b946dcad6d27a"),
    "yolox_tiny.onnx": (YOLOX + "yolox_tiny.onnx", pin("yolox_tiny", "packages/keystone-perception/src/keystone_perception/model_assets.py")),
    "yolox_s.onnx": (YOLOX + "yolox_s.onnx", pin("yolox_s", "packages/keystone-perception/src/keystone_perception/model_assets.py")),
    "plate_det.onnx": ("https://huggingface.co/faisalthaheem/open-lpr-models/resolve/aed0df35ec2891c5a90437041ebeadb592cc516b/onnx/plate_yolox_tiny_640.onnx", "e5350bb2152eb44fa129b2438d1e39bbbf3c27accfe51cd893ce6e17d028d0b9"),
    "plate_ocr_xs.onnx": ("https://github.com/ankandrew/fast-plate-ocr/releases/download/arg-plates/cct_xs_v2_global.onnx", "8031afb5fdc6b4d80462c9d542f1284ebd2cfddf5dbacd62609848d7e2855f44"),
    "silero_vad.onnx": ("https://raw.githubusercontent.com/snakers4/silero-vad/63d4a2a7bfce8cd9bb39ed8fa0afcb5236d73e01/src/silero_vad/data/silero_vad.onnx", "f6f4407b41e05e277e7f5cfd9b9ae957b1dfe763c6076a934734c0b448e09b31"),
    "yamnet.onnx": ("https://huggingface.co/audiomagic/yamnet-onnx/resolve/f25b741c2f0bdc6d7e6db24b5fddda23347dbafd/yamnet.onnx", "d3835ffbbd4a1bb3e777f0ca217b5007907f5171dd5d17c4236b95b2af8f908e"),
    "whisper_tiny_enc_int8.onnx": (HF.format("onnx-community/whisper-tiny", "ff4177021cc41f7db950912b73ea4fdf7d01d8e7", "onnx/encoder_model_int8.onnx"), "03ff3c99ce804f79a42afd6212c9492eb75e55625926de66f8fc192e9567d336"),
    "yunet.onnx": ("https://media.githubusercontent.com/media/opencv/opencv_zoo/48b10fa505aeb51fbd127fc60a5c660040e823b7/models/face_detection_yunet/face_detection_yunet_2023mar.onnx", "8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4"),
}
FACE = {"det_500m.onnx": "5e4447f50245bbd7966bd6c0fa52938c61474a04ec7def48753668a9d8b4ea3a", "w600k_mbf.onnx": "9cc6e4a75f0e2bf0b1aed94578f144d15175f357bdc05e815e5c4a02b319eb4f"}

def get(url):
    return urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "ckbench"}), timeout=600).read()

for name, (url, sha) in ITEMS.items():
    p = OUT / name
    data = p.read_bytes() if p.exists() else get(url)
    d = hashlib.sha256(data).hexdigest()
    if sha and d != sha:
        print("MISMATCH", name, d); continue
    p.write_bytes(data); print("ok" if sha else "ok (no pin)", name, round(len(data) / 1e6, 1))
if not all((OUT / f).exists() for f in FACE):
    z = zipfile.ZipFile(io.BytesIO(get("https://github.com/deepinsight/insightface/releases/download/v0.7/buffalo_sc.zip")))
    for f, sha in FACE.items():
        data = z.read(next(n for n in z.namelist() if n.endswith(f)))
        assert hashlib.sha256(data).hexdigest() == sha, f
        (OUT / f).write_bytes(data); print("ok", f, round(len(data) / 1e6, 1))
