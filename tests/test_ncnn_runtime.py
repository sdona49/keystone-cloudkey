"""ncnn sessions must match ONNX Runtime on real models. Needs KEYSTONE_NCNN_LIB and CKPORT_MODELS."""

import asyncio
import os
from io import BytesIO
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from keystone.config import EmbeddingsConfig
from keystone.embedder import CLIP_DIM, MOBILECLIP_MODEL, ClipOnnxEmbedder, _clip_vector
from keystone.ncnn_runtime import _input_shape, ncnn_files
from keystone.ort_runtime import create_onnx_session

PARAMS = sorted(Path(os.environ["CKPORT_MODELS"]).rglob("*.ncnn.param")) if "CKPORT_MODELS" in os.environ else []
needs_ncnn = pytest.mark.skipif(
    not (os.environ.get("KEYSTONE_NCNN_LIB") and os.environ.get("CKPORT_MODELS")), reason="ncnn build not available"
)


def test_padding_keeps_cosine_similarity():
    a, b = np.random.default_rng(0).standard_normal((2, 512))
    cosine = a @ b / np.linalg.norm(a) / np.linalg.norm(b)
    assert len(_clip_vector(a)) == CLIP_DIM
    assert np.dot(_clip_vector(a), _clip_vector(b)) == pytest.approx(cosine)


def test_input_shape_is_read_from_param(tmp_path):
    param = tmp_path / "m.ncnn.param"
    param.write_text("7767517\n1 1\nInput in0 0 1 in0 0=416 1=320 2=3\n")
    assert _input_shape(param) == [1, 3, 320, 416]
    param.write_text("7767517\n1 1\nInput in0 0 1 in0\n")
    with pytest.raises(ValueError, match="input size"):
        _input_shape(param)


def test_ncnn_is_off_without_the_library(tmp_path, monkeypatch):
    monkeypatch.delenv("KEYSTONE_NCNN_LIB", raising=False)
    for ext in ("param", "bin"):
        (tmp_path / f"m.ncnn.{ext}").touch()
    assert ncnn_files(tmp_path / "m.onnx") is None


@needs_ncnn
@pytest.mark.parametrize("path", PARAMS, ids=[p.stem for p in PARAMS])
def test_ncnn_matches_onnx_runtime(path, monkeypatch):
    onnx = path.with_name(path.name.replace(".ncnn.param", ".onnx"))
    ours, _ = create_onnx_session(onnx, threads=2)
    assert ours.get_providers() == ["ncnn"]
    monkeypatch.delenv("KEYSTONE_NCNN_LIB")
    reference, _ = create_onnx_session(onnx, threads=2)
    fixed = reference.get_inputs()[0].shape[2:]
    if all(isinstance(d, int) for d in fixed) and fixed != ours.get_inputs()[0].shape[2:]:
        pytest.skip("ONNX export is fixed at another size")
    x = np.random.default_rng(1).random(ours.get_inputs()[0].shape, dtype=np.float32)
    for a, b in zip(ours.run(None, {ours.get_inputs()[0].name: x}), reference.run(None, {reference.get_inputs()[0].name: x}), strict=True):
        assert a.shape == b.shape
        np.testing.assert_allclose(a, b, rtol=1e-2, atol=1e-2)


@needs_ncnn
def test_mobileclip_ranks_matching_text_first():
    config = EmbeddingsConfig(model=MOBILECLIP_MODEL, model_dir=str(Path(os.environ["CKPORT_MODELS"]) / "mobileclip2-s0"), auto_download=False)
    embedder = ClipOnnxEmbedder(config)

    async def run():
        out = BytesIO()
        Image.new("RGB", (320, 240), (220, 20, 20)).save(out, "JPEG")
        [image] = await embedder.embed_image_crops(out.getvalue(), [(0, 0, 1, 1)])
        return image, [await embedder.embed_text(t) for t in ("a plain red image", "a plain blue image")]

    image, (red, blue) = asyncio.run(run())
    assert np.dot(image, red) > np.dot(image, blue)
