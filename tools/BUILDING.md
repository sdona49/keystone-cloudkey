# The three compiled files

The release `binaries-1` holds what Debian does not ship for 32-bit ARM, or ships too slow for this CPU. All were
cross-compiled with GCC 15.2 for `-mcpu=cortex-a7 -mfpu=neon-vfpv4 -mfloat-abi=hard`. Build paths inside them were
overwritten with a placeholder. The licence texts are in [`licenses/`](../licenses).

| File | Source | Licence |
| --- | --- | --- |
| `ffmpeg-armv7` | https://github.com/FFmpeg/FFmpeg tag `n7.1.2`, unmodified | LGPL 2.1 or later |
| `libncnn-armv7.so` | https://github.com/Tencent/ncnn tag `20261020`, unmodified | BSD 3-Clause |
| `pgvector-armv7-pg17.tar.gz` | https://github.com/pgvector/pgvector tag `v0.8.7`, unmodified | PostgreSQL |

- **ffmpeg:** `ffmpeg-armv7 -version` prints the full configure line. It is a static build without GPL or non-free parts.
- **ncnn:** `armhf-so.cmake` as the toolchain file, with `NCNN_SHARED_LIB=ON NCNN_C_API=ON NCNN_OPENMP=ON NCNN_VULKAN=OFF
  NCNN_BUILD_TOOLS=OFF NCNN_BUILD_EXAMPLES=OFF NCNN_BUILD_BENCHMARK=OFF`.
- **pgvector:** its C files compiled against the headers of Debian's `postgresql-server-dev-17` for armhf.

The models are not here. `ncnn_recipe.py` writes the instructions in `install/models`, and `deploy/rebuild.py` uses them to
rebuild the converted weights from the original downloads on the Cloud Key.

## The fast speech and description models
`install/extras/ck_ops.so` is `tools/fast/ck_ops.c`, a small library of operators for ONNX Runtime (MIT, like the rest of
this repository). This makes the same file, byte for byte, with `ziglang` 0.17.1 from PyPI:

```sh
cd tools/fast && python -m ziglang cc -target arm-linux-gnueabihf.2.36 -mcpu=cortex_a7 -O3 -shared -fPIC -s -I. ck_ops.c -o ck_ops.so -lm
```

`onnxruntime_c_api.h` is ONNX Runtime 1.21's own header, unmodified (MIT). The graphs (`.onnx`) and recipes (`.json`) in
`install/extras` hold no weights. They were made from the files that `install/extras.txt` lists, with Python packages
`onnx` and `numpy`, and `torch` for the last one:

```sh
cd tools/fast
python conformer.py model.int8.onnx ../../install/extras/speech/enc            # Parakeet 110M
python conformer.py encoder.int8.onnx ../../install/extras/speech-large/enc    # Parakeet 0.6B
python git_model.py pytorch_model.bin ../../install/extras/describe            # GIT-base
```

Each also writes the weights (`.bin`). `deploy/rebuild.py` makes the same weights on the Cloud Key and checks them.

**Why it is faster.** This CPU has no instruction for 8-bit dot products, and ONNX Runtime falls back to a slow way of
doing them. Here every number is at most 63, so that 32 products can be added up in 16 bits before they are widened. Each
column of weights gets as many steps as fit within that. The attention layers also run as one operator that stays inside
the CPU's small cache.
