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

The description model in `install/extras/describe` was made with `git_export.py` (the original PyTorch weights to two ONNX
graphs) and `git_recipe.py` (8-bit numbers, and the recipe that makes the same file on the Cloud Key). They need PyTorch
2.16, onnx 1.24 and onnxruntime 1.32 on a workstation:

```sh
python git_export.py pytorch_model.bin 224 work && python git_recipe.py pytorch_model.bin work install/extras/describe
```

The recipe for the speech model, in `install/extras/speech`, was made with onnx and onnxruntime 1.32 from the 8-bit file
that `install/extras.txt` lists:

```sh
python speech_recipe.py model.int8.onnx work && cp work/speech.json install/extras/speech/
```
