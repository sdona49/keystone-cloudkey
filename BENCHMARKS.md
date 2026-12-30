# Benchmarks

Measured on one UniFi Cloud Key Gen1 (MediaTek MT7623, four Cortex-A7 cores, 2 GB memory) on 28 to 30 December 2026,
with Keystone 0.1.15. Yours will differ with room temperature and what the cameras see.

## In short
- A camera event takes about 9 seconds with one object in it and 27 seconds with eight.
- A search takes 2 to 4 seconds, plus Protect's own lookup. The first search after a restart is slower.
- One picture takes 1.3 seconds. Keystone's standard search model took 27.6 on this device, at its stock CPU speed.
- The optional extras fit too: a written description takes 7 seconds, and a minute of speech 24 to 64.
- With descriptions it keeps up with about 30 [events an hour](#how-many-events-it-keeps-up-with), over all cameras together.
- [The largest model that fits](#the-largest-model-that-fits) lists the limit for every job. Time and heat set it, not memory.

## Whole events and searches
At 1.04 GHz, with search, faces and plates on, against a simulated Protect console. These were measured with 192x192 search
pictures and the smaller face finder. The current ones add about 0.6 s per object and 1.8 s per event with two pictures:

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
At 1.04 GHz with Keystone running. `tools/benchmark.sh` measures the same on yours:

| Model | As installed | Picture or text | Same model on ONNX Runtime |
| --- | --- | --- | --- |
| Picture to search vector (MobileCLIP2-S0) | **1.3 s** (ncnn) | 256x256 | 3.3 s |
| Find faces (SCRFD 2.5G) | **0.98 s** (ncnn) | 640x640 | 2.8 s |
| Recognise one face (ArcFace MobileFaceNet) | **0.24 s** (ncnn) | 112x112 | 0.51 s |
| Find licence plates (YOLOX tiny) | **0.98 s** (ncnn) | 416x416 | 2.6 s |
| Read one plate (CCT XS) | **0.15 s** (ONNX Runtime) | 128x64 | same |
| Search text to vector (MobileCLIP2-S0) | **1.0 s** (ONNX Runtime) | 77 tokens | same |

[ncnn](https://github.com/Tencent/ncnn) and ONNX Runtime are the two programs that can run these models. This port uses
ncnn where it is faster.

A search through 20,000 stored vectors without an index took 2.1 s. Keystone used 424 to 549 MB of memory and the database 68 to
134 MB. About 1.4 GB stayed free.

## Why this search model
Keystone's standard model is too slow here, so the port uses Apple's smaller MobileCLIP2-S0. The accuracy test looks for
the right photo among 500 from COCO val2017, using one caption for each. Times are at Ubiquiti's stock 747.5 MHz.

| Model and picture size | One picture | Right photo first | In the top 5 |
| --- | --- | --- | --- |
| CLIP ViT-L/14 (uint8), 224x224, Keystone's standard | 27.6 s | 65% | 89% |
| **MobileCLIP2-S0, 256x256, used here** | **1.7 s** | **69%** | **94%** |
| MobileCLIP2-S0, 224x224 | 1.3 s | 68% | 94% |
| MobileCLIP2-S0, 192x192, used until 30 December | 1.0 s | 63% | 90% |
| MobileCLIP2-S0, 160x160 | 0.7 s | 58% | 86% |
| MobileCLIP2-S0, 128x128 | 0.4 s | 52% | 82% |

These are everyday photos with written captions, not camera footage, so they compare the models. They do not predict how
well a search finds your events.

Pictures saved at 192x192 stay searchable next to new ones at 256x256, because the model is the same. With half of the
photos at each size, the right one came first 64 to 67% of the time.

## The largest model that fits
For each job, what the next step up brings and costs on this device, at 1.04 GHz. Accuracy is on public photos and
recordings, and only compares models with each other.

| Job | In use | Next steps tried | What stops them |
| --- | --- | --- | --- |
| Search | MobileCLIP2-S0 at 256: 69%, 1.3 s | S2 at 224: 72%, 3.1 s. S3 at 256: 76%, 7.2 s and 470 MB | An event has up to eight objects, and each needs one picture. S0 at 320 is no better |
| Finding faces | SCRFD 2.5G at 640: finds 80%, 0.98 s | SCRFD 10G at 640: 85%, 2.6 s | Time, for few more faces that are large enough to recognise |
| Recognising faces | MobileFaceNet, 0.24 s | ResNet-50, 1.2 s and 560 MB | Memory next to speech, and every saved face would need enrolling again |
| Finding plates | YOLOX tiny at 416: 83%, 0.98 s | The same at 512: 81%, at 640: 71% | Nothing: 416 is best on 300 public photos |
| Speech | Parakeet 0.6B for as much as time allows, then 110M (`speech best`) | 0.6B for everything | 1.7 s per second of talking, and Protect waits 120 s |
| Descriptions | GIT-base, 7.4 s | GIT-large, 21 s | It names a person in 94% of photos against 92%, for three times the time |
| Third-party cameras | YOLOX-nano, 0.45 s | YOLOX-tiny, about 1 s | One picture a second is the least that follows a moving person |

The faces are 1,470 of the [WIDER FACE](http://shuoyang1213.me/WIDERFACE/) validation set. The old finder, SCRFD 500M at 320x320, found
63% of them in 0.10 s, and 17% of those smaller than a twenty-fifth of the picture. The new one finds 53% of the small ones.

**Everything at once.** A clip with 23 seconds of talking, two descriptions, and the search, face and plate models all ran at the
same time without running out of memory. The clip took 19 s, because the speech server uses only the fast model while
something else waits. The CPU reached 86 °C and was slowed down for a while, so heat is what more work would run into first.

## How many events it keeps up with
**These are estimates.** `tools/capacity.py` plays random events through one queue and counts what is not finished within the
120 seconds that Protect waits. The times it uses were measured on real events, all from one camera: 9 to 11 s to describe a
snapshot, 20 to 38 s for a clip, and 20 to 65 s for speech with `speech best`. Search, faces and plates alone take 6 to 16 s
for a clip. It counts six in ten events as having someone talking. This is the share that would come too late:

| Events an hour, all cameras together | Search, faces, plates | With descriptions | With descriptions and `speech best` |
| --- | --- | --- | --- |
| 10 | 0% | 0% | 0% of events, 10% of speech |
| 20 | 0% | 0% | 0% of events, 23% of speech |
| 30 | 0% | 0% | 1% of events, 35% of speech |
| 60 | 0% | 5% | 7% of events, 70% of speech |
| 120 | 0% | 34% | 36% of events, 97% of speech |

Speech goes last, so it suffers first. `speech on` is quicker: about 8% late at 20 events an hour, and 18% at 30. The real
figure for speech should be a little better, because it switches to the quicker model when something else waits. Events that
come in bursts do worse than these. Late work is dropped, and Protect keeps its recording and its own detection.

## CPU speed and heat
Ubiquiti runs this CPU at 747.5 MHz and the port runs it at 1.04 GHz. The firmware does not slow the CPU down when it
gets hot, so `keystone-clock.service` does: back to 747.5 MHz at 85 °C, and up again at 80 °C. This test ran without it:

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
Measured on 29 and 30 December 2026 at 1.04 GHz, through Keystone's own code, with Keystone running and otherwise idle:

| Extra | Test | Time | Memory while in use |
| --- | --- | --- | --- |
| Speech (`speech on`, Parakeet 110M) | 60 s of steady talking | 24 to 35 s | 185 MB |
| | 24 s of steady talking | 10 s | |
| Speech (`speech best`, with Parakeet 0.6B) | 60 s of steady talking, a third of it by the large model | 64 s | 690 MB |
| | 24 s of steady talking, all of it by the large model | 43 s | |
| Speech, small (Moonshine tiny) | 60 s of steady talking, 2 clips | 61 to 66 s | 141 MB |
| | 6.6 s clip | 5.5 s | |
| | 25 s clip with 15 s of quiet, distant speech | 16 s | |
| | 20 s clip of noise only | 5 s, and no words made up | |
| Description (GIT-base) | one picture | 6.8 to 7.5 s | 253 MB |
| Camera detection (YOLOX-nano, ncnn) | one picture at 416x416 | 0.45 s | 107 MB |

The first clip after 5 idle minutes also loads the speech model: 5 to 14 s. The large one is 600 MB and the flash reads
23 MB/s, so its file is kept in memory that nothing else uses. When it isn't there, less of a clip is written by it.

The description model stays loaded, because Protect waits only 15 s for an AI Summary that you ask for by hand. That one
also skips the search for new faces and uses the nearest key frame. Getting it from a 10 s clip at 1080p60 takes 1.1 s,
and the exact moment took 5 to 7 s.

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

The last line drops because a close-up says less about the rest of the photo. Each closer look adds 7 s, and there are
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

The large model was compared with the 110M one on single sentences from the same public sets, 300 from meetings with the
microphone on the table and 150 read aloud, in this port's own format:

| | Parakeet 110M (`speech on`) | Parakeet 0.6B (added by `speech best`) |
| --- | --- | --- |
| Meeting, microphone on the table | 44% | 33% |
| Read aloud, harder voices | 6% | 4% |
| The same meetings as 20 one-minute clips, start to finish | 40% | 34% |

**Why these models are faster than their published files.** ONNX Runtime has no fast 8-bit code for this CPU. This port brings
its own operators, `ck_ops.so`, and [tools/BUILDING.md](tools/BUILDING.md) says how they work. The 110M model needs 10 s for a
clip that took 21 with ONNX Runtime's own code, with the same share of wrong words. A description needs 7.4 s instead of 8.9.

YOLOX-nano scores
25.8% on COCO against 32.8% for YOLOX-tiny, according to its authors, so it misses more small and distant objects.

Tried and dropped: Canary 180M (42% of the meeting words wrong, no better than Parakeet 110M for the time), SmolVLM-256M took over a minute for one of the five parts it cuts a picture into, and Whisper tiny through sherpa-onnx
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
