# Third-party material

This port's own files are under the [Apache License 2.0](LICENSE). The rest keeps its own licence.

| What | Source | Licence | How it is used |
| --- | --- | --- | --- |
| Keystone | [seeARMS/keystone](https://github.com/seeARMS/keystone) | Apache 2.0, see `NOTICE` on the `cloudkey` branch | source on the `cloudkey` branch, modified |
| ffmpeg 7.1.2 | [FFmpeg n7.1.2](https://github.com/FFmpeg/FFmpeg/tree/n7.1.2) | [LGPL 2.1 or later](licenses/ffmpeg-LGPL-2.1.txt) | compiled, in the release `binaries-1` |
| ncnn 20261020 | [Tencent/ncnn 20261020](https://github.com/Tencent/ncnn/tree/20261020) | [BSD 3-Clause and others](licenses/ncnn-LICENSE.txt) | compiled, in the release `binaries-1` |
| pgvector 0.8.7 | [pgvector v0.8.7](https://github.com/pgvector/pgvector/tree/v0.8.7) | [PostgreSQL](licenses/pgvector-LICENSE.txt) | compiled, in the release `binaries-1` |
| MobileCLIP2-S0 | [apple/ml-mobileclip](https://github.com/apple/ml-mobileclip) | [Apple, **research only**](install/models/mobileclip2-s0/LICENSE) | converted graph here, weights downloaded at install |
| SCRFD and ArcFace faces | [deepinsight/insightface](https://github.com/deepinsight/insightface) | **non-commercial research only** | converted graphs here, weights downloaded at install, the face finder from the copy at [immich-app/buffalo_m](https://huggingface.co/immich-app/buffalo_m) |
| Plate detector | [faisalthaheem/open-lpr-models](https://huggingface.co/faisalthaheem/open-lpr-models) | Apache 2.0 | converted graph here, weights downloaded at install |
| Plate reader | [ankandrew/fast-plate-ocr](https://github.com/ankandrew/fast-plate-ocr) | MIT | downloaded at install |
| YOLOX-nano (extras) | [Megvii-BaseDetection/YOLOX](https://github.com/Megvii-BaseDetection/YOLOX) | Apache 2.0 | converted graph here, weights downloaded by `features.sh` |
| GIT-base COCO (extras) | [microsoft/git-base-coco](https://huggingface.co/microsoft/git-base-coco) | MIT | graphs here, weights downloaded by `features.sh` |
| Parakeet TDT-CTC 110M, English (extras) | [nvidia/parakeet-tdt_ctc-110m](https://huggingface.co/nvidia/parakeet-tdt_ctc-110m) by NVIDIA and Suno, packed by [k2-fsa/sherpa-onnx](https://github.com/k2-fsa/sherpa-onnx) | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) | graph here, weights downloaded and repacked by `features.sh` |
| Parakeet TDT 0.6B v2, English (extras) | [nvidia/parakeet-tdt-0.6b-v2](https://huggingface.co/nvidia/parakeet-tdt-0.6b-v2) by NVIDIA, packed by [k2-fsa/sherpa-onnx](https://github.com/k2-fsa/sherpa-onnx) | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) | graph here, weights downloaded and repacked by `features.sh speech best` |
| ONNX Runtime 1.21 C header | [microsoft/onnxruntime](https://github.com/microsoft/onnxruntime) | MIT | `tools/fast/onnxruntime_c_api.h`, unmodified |
| Moonshine tiny, English (extras) | [moonshine-ai/moonshine](https://github.com/moonshine-ai/moonshine), packed by [k2-fsa/sherpa-onnx](https://github.com/k2-fsa/sherpa-onnx) | MIT | downloaded by `features.sh` |
| Silero VAD (extras) | [snakers4/silero-vad](https://github.com/snakers4/silero-vad) | MIT | downloaded by `features.sh` |
| sherpa-onnx (extras) | [k2-fsa/sherpa-onnx](https://github.com/k2-fsa/sherpa-onnx) | Apache 2.0 | downloaded by `features.sh` |
| Debian and Python packages | `install/debs.txt`, `install/wheels.txt` | each package's own | downloaded at install |

A converted graph is a `.ncnn.param` or `.onnx` file without weights, and a `.json` recipe that rebuilds the weights from
the original download.
No model weights are in this repository. How the compiled files were built is in [tools/BUILDING.md](tools/BUILDING.md).

UniFi, UniFi Protect, Cloud Key and AI Key are Ubiquiti's names. This project is not made, supported or endorsed by
Ubiquiti, and no Ubiquiti firmware or programs are included.
