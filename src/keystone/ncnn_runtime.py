"""Optional ncnn CPU sessions for 32-bit ARM hosts, where ncnn's Cortex-A7 kernels beat ONNX Runtime.

Set KEYSTONE_NCNN_LIB to a libncnn.so built with its C API. A model then runs on ncnn when
``<model stem>.ncnn.param`` and ``.ncnn.bin`` sit next to its ``.onnx`` file; every other model,
and any model whose ncnn files fail the startup check, stays on ONNX Runtime.
"""
# ponytail: fp32, single-input models with a fixed input size only; add int8 if fp32 stops being fastest.

from __future__ import annotations

import ctypes as C
import logging
import os
import threading
from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np

LOG = logging.getLogger(__name__)
NCNN_PROVIDER = "ncnn"
_REDUCED_PRECISION = ("fp16_packed", "fp16_storage", "fp16_arithmetic", "bf16_storage")


@lru_cache(maxsize=1)
def _lib() -> Any:
    lib = C.CDLL(os.environ["KEYSTONE_NCNN_LIB"])
    ptr, integer, text = C.c_void_p, C.c_int, C.c_char_p
    for name, result, args in (
        ("ncnn_option_create", ptr, ()),
        ("ncnn_option_destroy", None, (ptr,)),
        ("ncnn_option_set_num_threads", None, (ptr, integer)),
        *((f"ncnn_option_set_use_{kind}", None, (ptr, integer)) for kind in _REDUCED_PRECISION),
        ("ncnn_net_create", ptr, ()),
        ("ncnn_net_destroy", None, (ptr,)),
        ("ncnn_net_set_option", None, (ptr, ptr)),
        ("ncnn_net_load_param", integer, (ptr, text)),
        ("ncnn_net_load_model", integer, (ptr, text)),
        ("ncnn_net_get_input_name", text, (ptr, integer)),
        ("ncnn_extractor_create", ptr, (ptr,)),
        ("ncnn_extractor_destroy", None, (ptr,)),
        ("ncnn_extractor_input", integer, (ptr, text, ptr)),
        ("ncnn_extractor_extract", integer, (ptr, text, C.POINTER(ptr))),
        ("ncnn_mat_create_3d", ptr, (integer, integer, integer, ptr)),
        ("ncnn_mat_destroy", None, (ptr,)),
        ("ncnn_mat_get_w", integer, (ptr,)),
        ("ncnn_mat_get_h", integer, (ptr,)),
        ("ncnn_mat_get_c", integer, (ptr,)),
        ("ncnn_mat_get_elemsize", C.c_size_t, (ptr,)),
        ("ncnn_mat_get_channel_data", ptr, (ptr, integer)),
    ):
        function = getattr(lib, name)
        function.restype, function.argtypes = result, list(args)
    return lib


def ncnn_files(model_path: Path) -> tuple[Path, Path] | None:
    """The ncnn files next to ``model_path``, when ncnn is configured and both exist."""
    if not os.environ.get("KEYSTONE_NCNN_LIB"):
        return None
    param, weights = (model_path.with_name(f"{model_path.stem}.ncnn.{ext}") for ext in ("param", "bin"))
    return (param, weights) if param.is_file() and weights.is_file() else None


def _input_shape(param: Path) -> list[int]:
    """[1, C, H, W] from the Input layer, e.g. ``Input in0 0 1 in0 0=416 1=416 2=3``."""
    for line in param.read_text(encoding="ascii").splitlines():
        if line.startswith("Input "):
            sizes = dict(part.split("=", 1) for part in line.split() if "=" in part)
            if {"0", "1", "2"} <= sizes.keys():
                return [1, int(sizes["2"]), int(sizes["1"]), int(sizes["0"])]
    raise ValueError(f"{param} does not state its input size")


class NcnnSession:
    """The part of ``onnxruntime.InferenceSession`` Keystone uses, for one fixed-size image model.

    ``onnx_session`` supplies input and output names and shapes and is not kept.
    """

    def __init__(self, files: tuple[Path, Path], onnx_session: Any, *, threads: int) -> None:
        inputs, self._outputs = onnx_session.get_inputs(), onnx_session.get_outputs()
        if len(inputs) != 1 or len(inputs[0].shape) != 4:
            raise ValueError("ncnn sessions need one NCHW input")
        self._inputs = [SimpleNamespace(name=inputs[0].name, type=inputs[0].type, shape=_input_shape(files[0]))]
        self._lib = lib = _lib()
        self._lock = threading.Lock()
        self._net = lib.ncnn_net_create()
        option = lib.ncnn_option_create()
        try:
            lib.ncnn_option_set_num_threads(option, max(1, threads))
            for kind in _REDUCED_PRECISION:
                getattr(lib, f"ncnn_option_set_use_{kind}")(option, 0)
            lib.ncnn_net_set_option(self._net, option)
        finally:
            lib.ncnn_option_destroy(option)
        if any((lib.ncnn_net_load_param(self._net, str(files[0]).encode()),
                lib.ncnn_net_load_model(self._net, str(files[1]).encode()))):
            raise RuntimeError(f"ncnn could not load {files[0]}")
        self._input_blob = lib.ncnn_net_get_input_name(self._net, 0)
        self._check(onnx_session)

    def _check(self, onnx_session: Any) -> None:
        name, shape = self._inputs[0].name, self._inputs[0].shape
        feed = {name: np.random.default_rng(0).random(shape, dtype=np.float32)}
        fixed = onnx_session.get_inputs()[0].shape[2:]
        if all(isinstance(d, int) for d in fixed) and list(fixed) != shape[2:]:
            # The ONNX export only accepts its own size, so there is no reference to compare with.
            if not all(np.isfinite(out).all() for out in self.run(None, feed)):
                raise ValueError("ncnn output is not finite")
            LOG.info("ncnn runs %s at %dx%d; the ONNX model is fixed at %s", name, *shape[2:], fixed)
            return
        for ours, reference in zip(self.run(None, feed), onnx_session.run(None, feed), strict=True):
            if ours.shape != reference.shape or not np.allclose(ours, reference, rtol=1e-2, atol=1e-2):
                raise ValueError("ncnn output differs from ONNX Runtime")

    def __del__(self) -> None:
        if getattr(self, "_net", None):
            self._lib.ncnn_net_destroy(self._net)

    def get_inputs(self) -> list[Any]:
        return self._inputs

    def get_outputs(self) -> list[Any]:
        return self._outputs

    def get_providers(self) -> list[str]:
        return [NCNN_PROVIDER]

    def run(self, output_names: list[str] | None, feed: dict[str, np.ndarray], _options: Any = None) -> list[np.ndarray]:
        batch = np.ascontiguousarray(feed[self._inputs[0].name], dtype=np.float32)
        wanted = [k for k, out in enumerate(self._outputs) if output_names is None or out.name in output_names]
        with self._lock:  # one inference at a time: each already uses every configured thread
            rows = [self._run_one(image, wanted) for image in batch]
        return [np.concatenate([row[i].reshape(self._shape(k, row[i])) for row in rows]) for i, k in enumerate(wanted)]

    def _shape(self, output: int, value: np.ndarray) -> list[int]:
        shape = [d if isinstance(d, int) else -1 for d in self._outputs[output].shape]
        if len(shape) == 2 and shape[1] > 0:
            return [-1, shape[1]]  # rows follow the input size, whatever the ONNX file declares
        if len(shape) == 3:
            return [1, *value.shape[-2:]]  # YOLOX [batch, anchors, 5 + classes], often unnamed
        return [d if d > 0 else -1 for d in shape]

    def _run_one(self, image: np.ndarray, wanted: list[int]) -> list[np.ndarray]:
        lib, (channels, height, width) = self._lib, image.shape
        mat = lib.ncnn_mat_create_3d(width, height, channels, None)
        extractor = lib.ncnn_extractor_create(self._net)
        try:
            for c in range(channels):  # ncnn pads each channel, so copy them separately
                C.memmove(lib.ncnn_mat_get_channel_data(mat, c), image[c].ctypes.data, image[c].nbytes)
            if lib.ncnn_extractor_input(extractor, self._input_blob, mat):
                raise RuntimeError("ncnn rejected the input")
            return [self._extract(extractor, f"out{k}".encode()) for k in wanted]
        finally:
            lib.ncnn_extractor_destroy(extractor)
            lib.ncnn_mat_destroy(mat)

    def _extract(self, extractor: Any, name: bytes) -> np.ndarray:
        lib, mat = self._lib, C.c_void_p()
        if lib.ncnn_extractor_extract(extractor, name, C.byref(mat)):
            raise RuntimeError(f"ncnn could not compute {name.decode()}")
        try:
            if lib.ncnn_mat_get_elemsize(mat) != 4:
                raise RuntimeError("ncnn returned a packed output")
            w, h, c = lib.ncnn_mat_get_w(mat), lib.ncnn_mat_get_h(mat), lib.ncnn_mat_get_c(mat)
            out = np.empty((c, h, w), dtype=np.float32)
            for k in range(c):
                C.memmove(out[k].ctypes.data, lib.ncnn_mat_get_channel_data(mat, k), out[k].nbytes)
            return out
        finally:
            lib.ncnn_mat_destroy(mat)
