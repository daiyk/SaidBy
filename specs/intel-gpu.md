# Intel graphics: what was chosen, how it works and what it gains

Written on 2026-12-23. The aim was to use the graphics built into Intel processors, which most PCs without an NVIDIA card have.

**In short.** On a laptop with an i9-13900H and its built-in Iris Xe graphics:

- A complete transcript with speakers (Whisper large-v3-turbo and pyannote) of a three-minute conversation took **154 s before and takes 42 s now**.
- The graphics account for a factor of 2.3 of that. The rest comes from a change to pyannote that helps on every device (see "Once per stretch").
- Taken alone, the graphics find the speakers 3.9 times as fast as the processor, and run large-v3-turbo 2 times, large-v3 about 1.4 times (without repeated decoding) and small 1.3 times as fast.
- The price is 5 to 11 seconds more for loading and more memory.

Everything here was measured on that one computer. Other Intel graphics have not been tried.

## What runs where

| Model | On Intel graphics | Stays on the processor |
|---|---|---|
| Whisper small, medium, large-v3-turbo, large-v3 | the encoder | voice detector, decoder |
| Whisper tiny, base | nothing | everything |
| pyannote community-1 | the voice-print network up to its pooling | segmentation, pooling, clustering |
| Nemotron 3 Diarization | nothing | everything |
| Cohere Transcribe 2 | nothing | everything |

When a model stays on the processor although Intel graphics are chosen, the app says so under the finished job.

- **Whisper tiny and base** gain too little for the longer loading and the extra memory (see the measurements).
- **Nemotron** already runs at about 50 times real time on the processor. Its encoder was correct and about 4 times as fast on the graphics, but took 7 seconds to prepare.
- **Cohere** (only the Nano model was tried) gave wrong output on this GPU, without any error message. OpenVINO's processor backend gives the right output for the same network, so the fault is in the graphics part or its driver. The gain would have been about a factor of 2 on half of the work. [Someone else](https://huggingface.co/jinhwan000/cohere-transcribe-2.0-nano-ov) reports correct results on an Arc 130V after computing the position tables in 32 bits, so this can be tried again.

## The options

| Option | Verdict |
|---|---|
| **OpenVINO** for the heaviest network, the rest unchanged | **Chosen.** Works on Iris Xe, wheels for Python 3.13, Apache-2.0, about 70 MB more in the app |
| PyTorch's own Intel support (`xpu`) | Does not support Iris Xe and UHD graphics. Basic operations [hang on exactly this chip](https://github.com/intel/torch-xpu-ops/issues/3884). A download of 1.2 to 1.5 GB. Works on newer Arc graphics |
| CTranslate2 (Whisper's engine) | Has no Intel, Vulkan, OpenCL or DirectML backend, and none on its roadmap |
| All of Whisper in OpenVINO GenAI | The fastest in a first try (see below), but it lacks what this app's results rely on |
| DirectML, Windows ML | [DirectML](https://github.com/microsoft/DirectML) only gets maintenance. Windows ML downloads its Intel part on demand, and its licence allows data collection |
| whisper.cpp with Vulkan or SYCL | No official Windows builds with either, and a second Whisper engine beside the present one |
| optimum-intel | [Needs an older transformers](https://pypi.org/pypi/optimum-intel/json) than this project uses |

**All of Whisper in OpenVINO GenAI** took about 13 to 15 seconds for a two-minute clip with large-v3-turbo, with the same word error rate. The way chosen here took 48 seconds for the same clip, and the processor 72; both numbers include one stretch that was decoded six times. Version 2026.5.1 has no retry when the text repeats itself, no measure of how certain the text is, no voice detector and no progress, decodes without comparing alternatives unless asked, and needs its own copy of every model. Its word timing can also [crash its process](https://github.com/openvinotoolkit/openvino.genai/issues/5262), so it too would have to run apart from the app. It is the first thing to look at again if more speed is wanted.

## How it works

`speech_pipeline/devices.py` knows a device `intel`. Four files do the work:

- `intel.py` finds the graphics and gives an engine a `Network` that it can call like a function.
- `intel_helper.py` is the process that runs OpenVINO.
- `engines/whisper_encoder.py` and `engines/speaker_embeddings.py` build the two networks.

**No second download.** Both networks are built from the files the user already has: Whisper's encoder from CTranslate2's `model.bin`, the voice-print network from the loaded pyannote model. Whisper keeps everything else: the voice detector, language detection, the decoder with its retries, and word times. Only `WhisperModel.encode` is replaced.

**Always in a process of its own.** Python cannot catch a crash inside a graphics driver. On this computer (driver 31.0.101.4502 of June 2023) about 1 to 4 of 100 processes crash when OpenVINO starts: the driver sometimes reports a limit of 0, and OpenVINO divides by it. The app must survive that, so a lost helper is started again. If the same piece of work fails again, the engine continues on the processor and the log says why. With the real driver, 473 starts of the helper had 11 such crashes, and all 473 gave the right result. A helper whose driver hangs is ended after 30 to 130 seconds; with the second try, it can take several minutes until the processor takes over.

**What is checked.** The voice-print network is compared with the processor once after loading. Results that are not numbers count as a failure. Both lead back to the processor. Whisper's encoder is not compared, so a wrong result on other graphics would only show in the transcript.

**The choice of device.** *Automatic* prefers NVIDIA, then Apple, then Intel graphics if they look faster than the processor, then the processor. "Look faster" means at least 150 billion half-precision operations per second for each processor thread. That limit is a careful guess between two computers: this one has 230, and a UHD 770 beside an i5-13500 has 79 and [was slower than its processor](https://huggingface.co/jermalk/PhoWhisper-large-int8-ov), though with all of Whisper in OpenVINO. Below the limit, Intel graphics can still be chosen by hand.

**Privacy.** The `openvino` package brings `openvino-telemetry`, which reports each import to Google Analytics. `privacy.py` switches that off and hides the package before OpenVINO is loaded, and the installed app does not contain it.

## Once per stretch: pyannote on every device

pyannote cuts a recording into overlapping stretches of ten seconds and computes one voice print per speaker of each stretch. It ran the whole network three times for that, on the same sound. Nearly all of the network does not depend on the speaker, so it now runs once per stretch. The result is the same, and the processor needs a third of the time. **This has nothing to do with the graphics**, so the tables list it apart.

## Measurements

One laptop: i9-13900H (20 threads), Iris Xe with driver 31.0.101.4502, 32 GB of memory, plugged in, Windows 11. One process at a time, times without loading. *Processor* is what this app does without a graphics card: 8-bit Whisper with 13 threads.

### A complete transcript with speakers

Whisper large-v3-turbo with word times, pyannote, and the joining of both, as the app does it:

| Recording | Before this change | Processor now | Intel graphics now | Gain from the graphics | Gain in all |
|---|---|---|---|---|---|
| 179 s, 4 speakers | 153.8 s | 95.9 s | 42.4 s | 2.3x | 3.6x |
| 215 s, 5 speakers | 185.2 s | 113.6 s | 48.2 s | 2.4x | 3.8x |

(First row: *before* and *Intel* are averages of 2 runs, at most 2% apart; the rest are single runs.) Loading both models takes 18 s on the processor and 29 s with the graphics.

On the processor, the result is the same file as before, to the last digit. With the graphics, 661 of 666 and 680 of 685 words are the same apart from capitals and punctuation, and of those all but 2 have the same speaker.

### Speakers: pyannote community-1

| Recording (VoxConverse) | Before this change | Processor, once per stretch | Intel graphics | Gain from the graphics alone |
|---|---|---|---|---|
| 179 s, 4 speakers (middle of 3 runs) | 85.1 s | 28.1 s | 7.3 s | 3.8x |
| 198 s, 7 speakers, of which 6 were found | 88.0 s | 31.1 s | 7.9 s | 3.9x |
| 215 s, 5 speakers | 96.0 s | 33.6 s | 8.6 s | 3.9x |

The speaker error rate is the same in all three columns: 6.5%, 1.7% and 1.6%.

Once per stretch also helps on an NVIDIA card. On the RTX 4090 Laptop GPU of the same computer the three recordings took 1.1 to 1.5 s instead of 2.6 to 3.3 s once the card had warmed up, with the same error rates.

### Speech: Whisper

The encoder and the decoder were timed apart, on the same 35 windows of 30 seconds (one audiobook reading, three conversations):

| Model | Encoder, processor | Encoder, Intel | Gain | Decoder (always the processor) | Both together |
|---|---|---|---|---|---|
| small | 1.13 s | 0.35 s | 3.2x | 1.8 s | 1.4x |
| large-v3-turbo | 5.84 s | 1.87 s | 3.1x | 1.3 s | 2.2x |
| large-v3 | 5.95 s | 1.85 s | 3.2x | 8.2 s | 1.4x |

The seconds are middle values for one window, without the first of each run; *both together* compares the sums over all windows. So **large-v3-turbo gains most**: about four fifths of its time is the encoder. The decoder of large-v3 takes longer than its encoder, and it stays on the processor.

A whole recording, an 8.6-minute reading from LibriSpeech, as the app does it for subtitles without speakers:

| Model | Processor | Intel graphics | Gain | Word error rate |
|---|---|---|---|---|
| base (graphics forced; the app leaves it on the processor) | 34.8 s | 30.5 s | 1.1x | 7.7% and 8.9% |
| small | 89.0 s | 69.9 s | 1.3x | 5.8% and 5.7% |
| large-v3-turbo | 205.6 s | 105.8 s | 1.9x | see below |
| large-v3-turbo, without the last window | 171.1 s | 83.8 s | 2.0x | |

Each is the average of 2 runs, which were at most 4% apart.

**Whole recordings with large-v3 cannot be compared by their total time.** Its decoder gets caught in repetitions ("I don't know I don't know ..."), on the processor and on the graphics alike, and faster-whisper then decodes the same window up to five more times with random choices. One run took 702 s on the processor and 1,103 s with the graphics, another (the first 5 minutes) 554 s and 370 s, and more than half of the second pair was such retries. The table of windows above has no retries and is the fair comparison. Of its 105 pairs of windows, one would have been retried with the graphics and none on the processor.

The same happens to large-v3-turbo at the very end of this recording: Whisper gets a window with almost no sound and invents a few words. They differ from run to run, on both devices, and so does the word error rate (4 to 7%). This was so before the graphics were used. It can cost more than the graphics save: a one-minute clip that stops in the middle of a sentence took 16 s in one run and 40 to 44 s in four others, with the encoder needing the same 1.9 s for each window.

### The price

| | Processor | Intel graphics |
|---|---|---|
| Loading large-v3-turbo | 3 s | 10 s |
| Loading small | 2 s | 7 s |
| Loading pyannote | 14 s | 20 s |
| Memory for large-v3-turbo, at most and after the work | 1.9 GB, 1.0 GB | 5.8 GB, 2.6 GB |
| Memory for large-v3 | 4.7 GB, 1.7 GB | 8.7 GB, 3.3 GB |
| Memory for pyannote | 1.2 GB, 0.8 GB | 1.4 GB, 1.0 GB |
| Processor time for the reading with large-v3-turbo | 2,650 s | 850 s |

The app loads a model once and keeps it, so the longer loading counts once. With large-v3-turbo the processor does a third of the work, which leaves the computer more usable; with small it is three quarters.

### Is the processor treated fairly?

Whisper uses two thirds of the threads, here 13. On this laptop 4 threads were about 10% faster than 13, so part of the gain would go away with a better number of threads. The number was left alone: it was chosen on another computer, where 12 were faster than 4.

### Accuracy of the encoder

Largest difference from CTranslate2 with 32-bit numbers, for one window of large-v3-turbo:

| | Largest difference | Middle error of a frame |
|---|---|---|
| Intel graphics, 32 bits | 0.0001 | |
| Intel graphics, 16 bits (used) | 0.12 | 1.5% |
| Processor, 8 bits (used without graphics) | 0.26 | 6.5% |

So the network built here is the same as Whisper's, and on the graphics it is more exact than on the processor. Using 32 bits there would take 3.3 s for a window instead of 1.9 s.

## Try it on another computer

```bash
uv run python benchmarks/devices.py recording.wav --devices cpu intel --models whisper-large-v3-turbo pyannote-community-1
```

It prints the times and how far the results are apart. Reports from other Intel graphics would show whether the limit for the automatic choice is right.

## Not tried

- Any other Intel graphics, including Arc cards and the Core Ultra processors, where [others](https://github.com/ObscureAintSecure/TalkTrack/pull/138) report larger gains
- A newer driver than the one of June 2023
- Linux, where the user may need permission to use the graphics
- Whisper's word error rate on conversations, and languages other than English
- Remote Desktop, battery power and low-power modes
- The finished installer; the packaged app inside it was tried
- Whisper medium
