# <img src="speech_app/web/icon.svg" alt="" width="40" align="top"> SaidBy

Transcripts that show who said what, made on your own computer. SaidBy turns
audio and video into text, subtitles, or a transcript with speakers: a desktop
app for everyday use, and a command line and Python API underneath it.

- **Offline, on your own device.** Recordings and transcripts never leave the computer, and no usage statistics are sent. The internet is only used when you ask for it: to download a model or the NVIDIA add-on, or to check for a new version.
- **Uses the graphics hardware you have.** On Windows, an NVIDIA card makes transcripts many times faster and the graphics built into Intel processors about twice as fast. On Apple Silicon Macs, Whisper can use the Apple GPU (still experimental). Without any of them, everything runs on the processor.
- **No terminal needed.** Choose files, pick a model, press a button, save the result.
- **Nothing else to install.** No FFmpeg, no Python setup for people using the installer.
- **Models are interchangeable.** Whisper, Cohere Transcribe 2, pyannote and NVIDIA Nemotron can be mixed freely, and new ones are added in one place.

## The desktop app

You can find published builds on the [releases page](https://github.com/daiyk/SaidBy/releases).

- On an Apple Silicon Mac, open the disk image and drag SaidBy onto Applications. The app is not notarized by Apple. If macOS blocks the first start and you trust the download, choose *System Settings > Privacy & Security > Open Anyway*.
- On Windows 10 and 11, use the file ending in `-windows-setup.exe` for Intel and AMD PCs. If your release has no Windows installer, [build one locally](packaging/README.md). It installs for your account without administrator rights. Windows may show a SmartScreen warning because the installer has no Windows code-signing certificate.

For later versions, choose **About > Check for updates**. SaidBy checks only when you ask. On Windows, choose **Install update** to download the installer, then choose it again to install. SaidBy finishes any transcriptions and downloads, closes and reopens after setup. Your transcripts, models and settings stay in place. In a web browser, from source or in a build without an update key, **Open the download page** takes you to GitHub.

[packaging/README.md](packaging/README.md) describes how to build an installer yourself and how to publish a release. To run the app from the source:

```bash
uv sync
```

```bash
uv run speech-app
```

1. **Models**: on first start the app asks you to pick a speech model and downloads it. Add a speaker model if you want to know who spoke.
2. **Transcribe**: drop audio or video files onto the window (or choose them), pick *Text*, *Timestamps* or *Speakers*, and press the button. Files are processed one after another, with progress.
3. **Result**: read the transcript, click any line to hear it, search, rename speakers, then *Save as* TXT, SRT, VTT, JSON, or a file for MAXQDA, ATLAS.ti or NVivo, or copy the text.

Finished transcripts stay in the app until you remove them. Settings let you save a file automatically when a transcript is done, and on Apple Silicon Macs switch on the (still experimental) Apple GPU mode for Whisper, which is several times faster.

If no native window can be opened (some Linux desktops), the same interface opens in the web browser instead; `uv run speech-app --browser` asks for that directly.

### NVIDIA cards on Windows

The installer contains everything for running on the processor. If the PC has a suitable NVIDIA card, the app offers an add-on that makes transcripts many times faster: one click, a 2.6 GB download from PyTorch, and a restart. It takes 4.1 GB on disk, survives updates of the app, and can be added or removed at any time under *Settings > Graphics acceleration*. If it ever fails to load, the app works without it and says why.

- **Works with** cards from the GTX 900 series to the RTX 40 series that have at least 6 GB of memory, with driver 528.33 or newer.
- **Does not work with** the RTX 50 series yet: the CUDA 12.6 build of PyTorch does not support it, and Whisper's engine cannot use the newer builds.
- Uninstalling the app keeps your transcripts, models and the add-on in `%LOCALAPPDATA%\SpeechSpeakerRecognition` (the folder has the app's earlier name). Remove the add-on in the settings first, or delete that folder, to get the space back.

### Intel graphics

On Windows PCs with Intel graphics, such as those built into most Intel processors, the app can run a large part of Whisper and most of pyannote there. Nothing has to be installed or downloaded for it. It is chosen automatically when the graphics look faster than the processor and the NVIDIA add-on is not in use; *Settings > Graphics acceleration* changes that, and also lists the graphics hardware the app found. For a single job, use *Transcribe > More options > Run on*.

Measured on a laptop with an i9-13900H and its built-in Iris Xe graphics, against the same laptop's processor:

| | Gain from the graphics |
|---|---|
| A transcript with speakers, `whisper-large-v3-turbo` and pyannote | 2.3 times as fast |
| Speakers with pyannote | 3.9 times as fast |
| Speech with `whisper-large-v3-turbo` | 2.4 times as fast |
| Speech with `whisper-large-v3` | 1.5 times as fast |
| Speech with `whisper-small` | 1.3 times as fast |

- **Choose `whisper-large-v3-turbo`** if you use Intel graphics: it gains most, because most of its work can be moved there.
- Whisper tiny and base, Cohere and Nemotron stay on the processor. The app says so under the finished job.
- Loading a model takes 5 to 7 seconds longer, and Whisper needs more memory: up to 6 GB for large-v3-turbo and 9 GB for large-v3.
- If the graphics or their driver fail, the app continues on the processor.

Only this one laptop has been tried. [specs/intel-gpu.md](specs/intel-gpu.md) has all measurements, the reasons behind the choices, and a command that compares the devices of your computer.

## Models

Every model runs locally. Sizes are download sizes.

| Speech model | Size | Languages | Notes |
|---|---|---|---|
| `whisper-tiny` / `-base` / `-small` / `-medium` | 78 MB to 1.5 GB | about 100 | faster and less accurate the smaller they are |
| `whisper-large-v3-turbo` | 1.6 GB | about 100 | close to large-v3, several times faster |
| `whisper-large-v3` (default) | 3.1 GB | about 100 | the most accurate Whisper |
| `cohere-transcribe-2` | 4.3 GB | 14 | best published accuracy in its languages; word timing built in |
| `cohere-transcribe-2-nano` | 0.9 GB | 14 | small and fast |

Cohere's 14 languages: Arabic, Chinese, Dutch, English, French, German, Greek, Italian, Japanese, Korean, Polish, Portuguese, Spanish, Vietnamese.

| Speaker model | Size | Notes |
|---|---|---|
| `pyannote-community-1` (default) | 34 MB | any number of speakers; accepts a speaker count. Shipped inside the installer; downloading it separately needs a free Hugging Face account |
| `nemotron-3-diarization` | 397 MB | up to 8 speakers; cannot be given a speaker count. No account needed |

A model already in this computer's Hugging Face cache is found and reused instead of being downloaded again.

## Privacy

- `speech_pipeline` switches off the usage tracking of pyannote.audio, ONNX Runtime and OpenVINO, and puts Hugging Face's libraries in offline mode, before any of them is loaded.
- Models are only ever read from folders on disk. The pipeline never downloads anything.
- Downloads happen in a separate helper process, started only by the *Download* button or `speech-pipeline models download`. It stops when the app is closed.
- The NVIDIA add-on comes from PyTorch's own server, also only on request, and is used only if its SHA-256 matches the one built into the app. Looking for a card sends nothing anywhere.
- *Check for updates* asks GitHub for the release feed. It sends no recordings or transcripts. SaidBy verifies the project's signature on the download before installing it.
- The app's interface is served to its own window from `127.0.0.1` and is protected by a random key created at each start; it loads nothing from the internet.

## Command line

```bash
uv run speech-pipeline models                                   # what exists, what is installed
uv run speech-pipeline models download whisper-large-v3-turbo
uv run speech-pipeline models download nemotron-3-diarization
uv run speech-pipeline models download pyannote-community-1 --token hf_...
```

```bash
uv run speech-pipeline process talk.mp4                         # speakers, writes talk.srt
uv run speech-pipeline process talk.mp4 --mode timestamps       # subtitles without speakers
uv run speech-pipeline process talk.mp4 --mode transcribe       # plain text, writes talk.txt
uv run speech-pipeline process talk.mp4 -w cohere-transcribe-2 --diarization-model nemotron-3-diarization
uv run speech-pipeline process talk.mp4 --language de --min-speakers 2 --max-speakers 4 -f json
uv run speech-pipeline process talk.mp4 --start 600 --duration 300   # only minutes 10 to 15
uv run speech-pipeline batch recordings/ --mode diarize         # every media file in a folder
uv run speech-pipeline info talk.mp4
```

| Mode | What runs | Output |
|---|---|---|
| `transcribe` | speech model | plain text (`txt`) |
| `timestamps` | speech model with segment times | `srt` (default), `vtt`, `json`, `txt`, `maxqda`, `nvivo` |
| `diarize` (default) | speech model with word times + speaker model | the same, with speaker labels |

`maxqda` writes paragraphs starting with `[hh:mm:ss]`, which MAXQDA and ATLAS.ti turn into links to the recording; `nvivo` writes tab-separated timespan, speaker and text. The app explains the import under *Save as*.

Audio: wav, mp3, flac, ogg, opus, aac, m4a, wma, aiff. Video: mp4, mkv, mov, avi, webm, m4v, wmv, flv (the first audio track is used, and times follow the video's timeline).

Defaults can be set in a `.env` file; see [.env.example](.env.example).

## Python API

```python
from speech_pipeline import Config, SpeechPipeline

pipeline = SpeechPipeline(Config(
    mode="diarize",
    asr_model="whisper-large-v3-turbo",
    diarization_model="nemotron-3-diarization",
))
result = pipeline.process("talk.mp4", output_path="talk.srt")

for segment in result.segments:
    print(f"{segment.start:7.2f}  {segment.speaker}: {segment.text}")

pipeline.configure(asr_model="cohere-transcribe-2")   # only what changed is reloaded
```

## How it is built

```
speech_pipeline/          the engine, usable on its own
  audio.py                decode any file once with PyAV (FFmpeg is inside its wheels)
  catalog.py              the list of models: one entry per model
  engines/                one small adapter per model family
    base.py               the two interfaces: Transcriber and Diarizer
    faster_whisper_asr.py   Whisper (CTranslate2)
    cohere_asr.py           Cohere Transcribe 2 (transformers)
    whisper_encoder.py      Whisper's encoder on Intel graphics (OpenVINO)
    pyannote_diar.py        pyannote.audio 4
    speaker_embeddings.py   its voice prints: once per stretch, also on Intel graphics
    nemotron_diar.py        Nemotron 3 Diarization (transformers)
  align.py                gives each word a speaker; the same for every model pair
  assets/                 voice detector (fixes one in faster-whisper 1.2.1 that loses speech)
  pipeline.py             decode -> speakers -> speech -> align -> result
  devices.py              which devices this computer has, best first
  intel.py                finds Intel graphics and runs networks there
  intel_helper.py         the process that does so, apart from the app
  store.py, download.py   where models live; the only code here that goes online
  privacy.py              tracking and network switches
speech_app/               the desktop app
  core.py                 file queue, jobs, results, model downloads, settings
  server.py               local server behind the window
  updates.py              in-app updates on macOS (Sparkle) and Windows (WinSparkle)
  _winsparkle.py          Windows library calls and installer version checks
  graphics.py             lists the graphics hardware for the settings
  nvidia.py               finds an NVIDIA card and loads the add-on on Windows
  nvidia_install.py       downloads, checks and unpacks the add-on, in its own process
  keep_awake.py           no sleep and no macOS App Nap while a job runs
  web/                    the interface (plain HTML, CSS and JavaScript)
packaging/                installer builds and releases
benchmarks/               compares the devices of a computer
```

The pipeline only knows the two interfaces in `engines/base.py`, so models are swapped without touching it.

**Add a model an existing engine can run:** one `ModelSpec` entry in `catalog.py`.

**Add a new kind of model:** write a class with `load()` and `transcribe()` (or `diarize()`), then

```python
from speech_pipeline import catalog, engines

engines.register("my-engine", "my_package.my_module:MyTranscriber")
catalog.register(catalog.ModelSpec(id="my-model", kind=catalog.ASR, engine="my-engine", ...))
```

It then appears in the app, the command line and the API.

## Development

```bash
uv sync --group dev
```

```bash
uv run pytest
```

The tests need no model, no internet and no FFmpeg: they build tiny media files with PyAV and use stand-in models. Windows and Linux with NVIDIA cards get the CUDA build of torch with `uv sync --extra cuda`.

## What has been tried, and what has not

- Tried on an Apple M5 Max: the interface (driven in a web browser), decoding of every listed format, Whisper (tiny and large-v3, processor and Apple GPU), in-app download, and the packaged macOS app and its disk image.
- pyannote community-1 with its real weights and Whisper large-v3 on a 2:49 two-person radio interview.
- The MAXQDA, ATLAS.ti and NVivo files follow those programs' import documentation; they have **not** been imported into the programs themselves.
- On Windows 11 with an RTX 4090 Laptop GPU: the installer, the native window with its file chooser and drag and drop, a model download, the NVIDIA add-on, and transcripts with speakers on the processor and on the card (Whisper tiny and large-v3 turbo with pyannote and Nemotron, on a synthetic conversation of two voices).
- On macOS the native window opens and loads the interface, but its file chooser and drag and drop have **not** been clicked through yet.
- Cohere Transcribe 2 Nano was run with its real weights on short recordings, on the processor; its accuracy was not measured. The large Cohere model has only been run with randomly initialised weights, **not** with the real ones.
- Intel graphics: on the Iris Xe of an i9-13900H with a driver of June 2023, with pyannote and with Whisper small, large-v3-turbo and large-v3 (large-v3 only from the source, the others also in the packaged app). Other Intel graphics have **not** been tried.
- Linux, Windows 10 and other NVIDIA cards: not tried yet.

## Coming from version 0.1

- FFmpeg is no longer needed or installed; `librosa`, `pydub` and `soundfile` are gone.
- Models are downloaded explicitly (in the app, or `speech-pipeline models download`) instead of on first use.
- `--whisper-model large-v3` and `WHISPER_MODEL` still work. `pyannote/speaker-diarization-3.1` is replaced by `pyannote-community-1`.
- `HUGGINGFACE_TOKEN` is only used to download `pyannote-community-1`, not to run it.
- `batch` processes each file in one piece, so speaker labels stay consistent over a whole file; `--chunk-length` is ignored.
- Subtitle times are rounded to the millisecond instead of cut off.

## Credits and licence

This project is MIT-licensed. It builds on Whisper (OpenAI), faster-whisper and CTranslate2, Cohere Transcribe 2 (Cohere Labs), pyannote.audio and speaker-diarization-community-1 (pyannote, CC BY 4.0), Nemotron 3 Diarization (NVIDIA, OpenMDW 1.1), PyTorch, OpenVINO (Intel), Hugging Face Transformers, PyAV with FFmpeg, and pywebview. Details are in [speech_app/THIRD_PARTY_NOTICES.md](speech_app/THIRD_PARTY_NOTICES.md) and on the app's About page.
