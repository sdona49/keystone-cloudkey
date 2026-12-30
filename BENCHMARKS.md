# Benchmarks

Measured on one UniFi Cloud Key Gen1 (MediaTek MT7623, four Cortex-A7 cores, 2 GB memory) on 28 to 30 December 2026,
with Keystone 0.1.15. Yours will differ with room temperature and what the cameras see.

## In short
- A camera event takes about 7 seconds with one object in it and 20 seconds with eight.
- A search takes 2 to 4 seconds, plus Protect's own lookup. The first search after a restart is slower.
- One picture takes 0.7 seconds. Keystone's standard search model took 27.6 on this device, at its stock CPU speed.
- The optional extras fit too: a written description takes 9 seconds, and speech is written down faster than it was spoken.

## Whole events and searches
As installed, at 1.04 GHz, with search, faces and plates on, against a simulated Protect console:

| Test | Time |
| --- | --- |
| Event with 1 object | 6.6 s |
| Event with 4 objects | 15.1 s |
| Event with 8 objects | 20.0 s |
| First search after a restart | 7.5 s |
| Later searches | 2.0 to 3.7 s |

Four real events from Protect took 4.3, 9.5 and 11.6 seconds, and 41.6 for the first one after a restart. That is too
few to give an average.

## Each model
The middle result of three runs of `tools/benchmark.sh`, at 1.04 GHz with Keystone running. They agreed within 10%,
except for one 7.2 s on the first line's ONNX Runtime test:

| Model | As installed | Picture or text | Same model on ONNX Runtime |
| --- | --- | --- | --- |
| Picture to search vector (MobileCLIP2-S0) | **0.70 s** (ncnn) | 192x192 | 3.3 s, at 256x256 |
| Find faces (SCRFD 500M) | **0.11 s** (ncnn) | 320x320 | 0.31 s |
| Recognise one face (ArcFace MobileFaceNet) | **0.24 s** (ncnn) | 112x112 | 0.51 s |
| Find licence plates (YOLOX tiny) | **0.98 s** (ncnn) | 416x416 | 2.6 s |
| Read one plate (CCT XS) | **0.15 s** (ONNX Runtime) | 128x64 | same |
| Search text to vector (MobileCLIP2-S0) | **1.0 s** (ONNX Runtime) | 77 tokens | same |

[ncnn](https://github.com/Tencent/ncnn) and ONNX Runtime are the two programs that can run these models. This port uses
ncnn where it is faster. The search model's original file only accepts 256x256 pictures, so part of its gain comes from
the smaller picture.

A search through 20,000 stored vectors without an index took 2.1 s. Keystone used 424 MB of memory and the database 68 to
134 MB. About 1.4 GB stayed free.

## Why this search model
Keystone's standard model is too slow here, so the port uses Apple's smaller MobileCLIP2-S0. The accuracy test looks for
the right photo among 500 from COCO val2017, using one caption for each. Times are at Ubiquiti's stock 747.5 MHz.

| Model and picture size | One picture | Right photo first | In the top 5 |
| --- | --- | --- | --- |
| CLIP ViT-L/14 (uint8), 224x224, Keystone's standard | 27.6 s | 65% | 89% |
| MobileCLIP2-S0, 256x256 | 1.7 s | 69% | 94% |
| MobileCLIP2-S0, 224x224 | 1.3 s | 68% | 94% |
| **MobileCLIP2-S0, 192x192, used here** | **1.0 s** | **63%** | **90%** |
| MobileCLIP2-S0, 160x160 | 0.7 s | 58% | 86% |
| MobileCLIP2-S0, 128x128 | 0.4 s | 52% | 82% |

These are everyday photos with written captions, not camera footage, so they compare the models. They do not predict how
well a search finds your events.

## CPU speed and heat
Ubiquiti runs this CPU at 747.5 MHz and the port runs it at 1.04 GHz. The firmware does not slow the CPU down when it
gets hot, so `keystone-clock.service` does: back to 747.5 MHz at 85 °C, and up again at 75 °C. This test ran without it:

| Clock | One picture | Hottest, one busy event a minute | Hottest, non-stop load |
| --- | --- | --- | --- |
| 747.5 MHz, Ubiquiti's setting | 0.98 s | 78 °C | 83 °C after 12 minutes |
| **1.04 GHz, used here** | **0.72 s** | **81 °C** | **93 °C after 15 minutes** |
| 1.196 GHz | 0.64 s | 85 °C | not tested |
| 1.3 GHz | not measured | not tested | 90 °C, stopped by the test's 85 °C limit |

There were no wrong results or kernel errors at any speed that finished. A hot room will push the temperatures up.

## Optional extras
Keystone's own models for these are too slow here. The first stage of the smallest Whisper model alone takes over 13 s for
30 s of audio, and Keystone's smallest camera detector falls behind a single stream. `features.sh` installs smaller ones.
Measured on 29 December 2026 at 1.04 GHz, through Keystone's own code, with Keystone running and otherwise idle:

| Extra | Test | Time | Memory while in use |
| --- | --- | --- | --- |
| Speech (Parakeet 110M) | 60 s of steady talking, 3 clips | 34 to 48 s | 240 MB |
| Speech, small (Moonshine tiny) | 60 s of steady talking, 2 clips | 61 to 66 s | 141 MB |
| | 6.6 s clip | 5.5 s | |
| | 25 s clip with 15 s of quiet, distant speech | 16 s | |
| | 20 s clip of noise only | 5 s, and no words made up | |
| Description (GIT-base, 8-bit) | one picture | 8.7 to 9.3 s, 12 pictures | 246 MB |
| Camera detection (YOLOX-nano, ncnn) | one picture at 416x416 | 0.45 s | 107 MB |

The first clip or picture after 5 idle minutes also loads the model: about 17 s for speech and 21 s for a description.

What one camera costs, on a stream played at live speed with one picture a second:

| Stream | Nothing moving | Checking every picture |
| --- | --- | --- |
| 640x360, key frames only | 2% of the CPU | 40% |
| 1080p at 6.7 Mbit/s, key frames only | 15% | 60% |
| 1080p, every frame decoded, as Keystone does by default | 41% | fell behind |

Keystone only runs the detector while something moves, so a quiet camera costs the first figure. The extras share four slow
cores with search and faces, so an event with everything on takes the sum of the parts.

**How good they are.** GIT-base described 186 COCO photos with a person, vehicle or animal in them. 78% of its descriptive
words were also used by one of the five people who captioned the same photo, and it mentioned a person in 98% of the 116
photos where at least three of them did. These are everyday photos, not camera footage. Night, rain and distant subjects
will be worse.

Descriptions look where Protect saw the person, and look closer until the sentence names them. This was tried on 216 COCO
photos, with the photo's own labels standing in for Protect's boxes, against letting YOLOX-nano find the subject:

| | YOLOX-nano finds it | Protect's boxes |
| --- | --- | --- |
| Sentence names the person, 149 photos | 83% | 93% |
| Sentence names the subject when it fills less than a tenth of the photo, 73 photos | 62% | 92% |
| Descriptive words also used by a person, all 216 | 80% | 75% |

The last line drops because a close-up says less about the rest of the photo. Each closer look adds 8 s, and there are
three at most.

Speech was tried on public recordings with known words. This is the share of words that came out wrong, missing or extra:

| | Moonshine tiny (`speech small`) | Moonshine base | Parakeet 110M (`speech on`) |
| --- | --- | --- | --- |
| Meeting, microphone on the table | 49% | 39% | 33% |
| Meeting, microphone on each person | 37% | 32% | 32% |
| The same with steady noise, 5 dB below the voices | 72% | 63% | 64% |
| Read aloud, clean | 4% | 3% | 3% |
| Read aloud with steady noise, 5 dB below the voice | 16% | 9% | 7% |
| Read aloud, quiet, with a room's echo added | 51% | 30% | 14% |

The meeting is the hardest of these: ten minutes of quick, unscripted talk from the
[AMI corpus](https://groups.inf.ed.ac.uk/ami/corpus/) (EN2002), by several people who interrupt each other. The rest is
80 sentences from [LibriSpeech](https://www.openslr.org/12). These ran on a workstation with the same files. On the one
clip compared, the Cloud Key wrote nearly the same words. Cutting long clips into other lengths changed little.

Parakeet's published 8-bit file took 47 and 103 s for two of the same clips here, and 25 s to load. `features.sh` turns its
8-bit convolutions back into ordinary ones on the Cloud Key and keeps the rest at 8 bits. That takes 43 and 34 s, and 17 s to load.

YOLOX-nano scores
25.8% on COCO against 32.8% for YOLOX-tiny, according to its authors, so it misses more small and distant objects.

Tried and dropped: SmolVLM-256M took over a minute for one of the five parts it cuts a picture into, and Whisper tiny through sherpa-onnx
took 50 s for a 17 s clip.

## Run it yourself
On a Cloud Key with this port installed, as root:

```sh
curl -fsSL https://github.com/sdona49/keystone-cloudkey/archive/refs/heads/main.tar.gz | tar -xz -C /tmp
bash /tmp/keystone-cloudkey-main/tools/benchmark.sh
```

It takes about 4 minutes and changes nothing. Keystone keeps running, but it answers more slowly meanwhile. Every run
measures the models, a search over 20,000 stored vectors, memory and temperature.

The other tests used `tools/quality.py` (accuracy), `tools/clock2.sh` (speed and heat), `tools/run_e2e.sh` with
`tools/e2e.py` (whole events) and `tools/bench.py` with `tools/nbench.cpp` (single models). They were written for the
porting work and need test files that are not in this repository.
