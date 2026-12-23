# <img src="speech_app/web/icon.svg" alt="" width="40" align="top"> SaidBy

**Offline transcription and speaker diarization for Windows and macOS.**

SaidBy turns audio and video into searchable transcripts and subtitles on your computer. The desktop app shows who spoke when, so you can find a quote in a long interview, click the line to hear it and rename the speaker throughout the transcript.

**Transcribe entirely offline.** Once the models are installed, you can work on a disconnected laptop or an on-premises workstation. SaidBy never uploads your recordings or transcripts. You don’t need a cloud account or a separate server to transcribe.

On Windows, SaidBy can speed up both transcription and speaker labelling with **Intel graphics (OpenVINO)** or **NVIDIA GPUs (CUDA)**. You can also run every model on the CPU.

[Get started](#get-started) · [Offline setup](#offline-and-on-premises-use) · [Hardware acceleration](#hardware-acceleration) · [Command line](#command-line) · [Python API](#python-api)

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/screenshots/transcript-dark.png">
  <img src="docs/screenshots/transcript.png" width="1152" alt="A sample interview in SaidBy with Maya and Eli labelled by speaker, playback paused at 0:21 and the current line highlighted.">
</picture>

## Get started

Look for your platform on [GitHub Releases](https://github.com/daiyk/SaidBy/releases). If an installer is unavailable, you can [run from source](#run-from-source) or [build an installer](packaging/README.md). The desktop packages include Python, FFmpeg and the pyannote speaker model.

| Platform | Installation |
| --- | --- |
| Windows 10 or 11 on Intel or AMD PCs | Run the file ending in `-windows-setup.exe`. It installs for your account without administrator rights. |
| macOS on Apple Silicon | Open the `.dmg` and drag SaidBy into Applications. |

Windows may show a SmartScreen warning because the installer lacks a Windows code-signing certificate. The Mac app is currently unnotarized. See the [packaging notes](packaging/README.md#signing) for details.

1. **Choose a speech model.** Open **Models** and download **Whisper large-v3 turbo** for a good balance of speed and accuracy, or **Whisper small** for a smaller download. You can skip the download if the model is already available locally.
2. **Add recordings.** Drag audio or video files onto **Transcribe**. SaidBy processes queued files one at a time.
3. **Pick a mode.** Choose **Text**, **Timestamps** or **Speakers**, then select **Transcribe**.
4. **Review and export.** Check the transcript against the recording. Choose **Save as** to export a file, or enable automatic saving in **Settings → Saving**.

| Desktop mode | What you get | Export formats |
| --- | --- | --- |
| **Text** | A plain transcript for reading or editing | TXT |
| **Timestamps** | Timed segments for captions or subtitles | SRT, VTT, TXT, JSON and research formats |
| **Speakers** | Timed segments labelled by speaker, with each speaker’s share of speaking time shown in the app | The same formats, with speaker labels |

**Speakers** uses a second model to group speech by voice. This is called *speaker diarization*. SaidBy assigns labels such as *Speaker 1* and *Speaker 2* within each recording. You supply the names.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/screenshots/transcribe-dark.png">
  <img src="docs/screenshots/transcribe.png" width="1152" alt="SaidBy’s Transcribe screen with audio and video files in the queue and Speakers mode using Whisper large-v3 turbo and pyannote.">
</picture>

For qualitative research, **Save as** offers timestamped text for MAXQDA and ATLAS.ti, and tab-separated rows for NVivo. The app includes import instructions. These exports follow the programs’ documentation and still need testing in the programs themselves.

## Offline and on-premises use

SaidBy runs on each workstation. The desktop window and optional browser interface connect to a local server on `127.0.0.1`. Transcription, speaker labelling, search, playback and export all work offline. The app disables usage telemetry in its model libraries.

SaidBy connects to the internet only when you request a model from Hugging Face, the optional NVIDIA add-on from PyTorch, or an update from GitHub. Choose **About → Check for updates** to look for a new version. SaidBy verifies the download’s signature and waits for running work to finish before restarting. Builds without an update key, source runs and browser sessions link to the releases page.

### Prepare a disconnected workstation

If the workstation can go online during setup, install SaidBy, download a speech model and install the NVIDIA add-on if needed. Disconnect and transcribe a short recording in **Speakers** mode to check both models.

For a workstation that **must stay offline**, the Windows installer supports CPU and compatible Intel graphics out of the box. The NVIDIA add-on requires a separate download on the target PC.

1. On a connected computer, obtain the installer and use **Models** to download the speech model you want. The standard installer already includes `pyannote-community-1` for speaker labels.
2. Transfer the installer and the complete speech model folder from the [data folder](#where-your-data-stays) to the offline computer. Keep the model folder’s original name.
3. Set the environment variable `SPEECH_PIPELINE_BUNDLED_MODELS` to the parent folder of the models before launching SaidBy. For example, if you set it to `D:\SaidBy\Models`, place the Whisper files in `D:\SaidBy\Models\whisper-large-v3-turbo`.
4. Install and open SaidBy. Confirm both models appear in **Models**, then try a short recording.

For multiple workstations, you can [bundle models in your own installer](packaging/README.md#shipping-models-inside-the-app).

### Where your data stays

SaidBy keeps settings, downloaded models and transcript history in a per-user folder. The folder retains the app’s original name so upgrades can find existing data.

| Platform | Default data folder |
| --- | --- |
| Windows | `%LOCALAPPDATA%\SpeechSpeakerRecognition` |
| macOS | `~/Library/Application Support/SpeechSpeakerRecognition` |

Downloaded models are under `models`. Set `SPEECH_APP_DATA_DIR` to choose a different desktop data folder. For a fully local workflow, choose folders outside any cloud sync service for both app data and exports.

By default, SaidBy saves a small audio copy with each transcript for playback. Turn off **Settings → Saving → Keep audio for playback** before processing recordings if you only want to retain the transcript. Removing a transcript from the app also removes its playback copy. Original recordings and exported files stay where you saved them. Uninstalling the Windows app leaves the data folder in place.

## Hardware acceleration

Open **Settings → Graphics acceleration** to see the devices SaidBy detected. On Windows, **Automatic** prefers a usable NVIDIA GPU, then Intel graphics if SaidBy estimates they will beat the CPU. You can choose a default device there or override it for one job under **Transcribe → More options → Run on**.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/screenshots/graphics-dark.png">
  <img src="docs/screenshots/graphics.png" width="760" alt="Graphics acceleration settings with Intel Iris Xe selected automatically, the NVIDIA RTX 4090 Laptop GPU add-on available, and a CPU-only option.">
</picture>

| Hardware | What runs on it | Setup |
| --- | --- | --- |
| **Intel graphics** | OpenVINO accelerates the encoder in Whisper small, medium, large-v3 turbo and large-v3, plus part of pyannote’s speaker processing. The CPU handles the remaining work. | Included in the Windows installer. Uses the same model files as the CPU. |
| **NVIDIA GPU** | CUDA accelerates speech recognition and speaker diarization on compatible cards. | In the Windows app, choose **Get the add-on** and restart. Allow about 2.6 GB for the download and 4.1 GB on disk. |
| **CPU** | All speech and speaker models | Included. No dedicated GPU required. |
| **Apple Silicon** | Supported models can use Apple graphics. Whisper GPU support is experimental. | Enable **Run Whisper models on the Apple GPU** in Settings to try it. |

For **Intel integrated graphics**, start with Whisper large-v3 turbo and pyannote. Whisper tiny and base, Cohere Transcribe 2 and Nemotron run on the CPU when Intel graphics are selected. If the Intel driver fails during processing, SaidBy can continue on the CPU.

The **NVIDIA add-on** for Windows uses CUDA 12.6. It supports compatible cards from the GTX 900 through RTX 40 series with at least 6 GB of video memory and driver 528.33 or newer. The current add-on does not support the RTX 50 series.

### Measured performance

These Windows 11 tests used Whisper large-v3 turbo with pyannote on one laptop. The recordings and timing procedures differed between tests, so compare each GPU with the CPU time in its own row.

| Hardware | Recording | CPU only | With acceleration |
| --- | --- | --- | --- |
| [Intel Iris Xe, Core i9-13900H](specs/intel-gpu.md) | 2 min 59 s, four speakers | 95.9 s | 42.4 s, excluding model loading |
| [NVIDIA RTX 4090 Laptop GPU](packaging/README.md#what-has-been-tried) | 3 min 13 s | 165 s | 8 s with models loaded, 16–55 s on the first run |

## Models and media

Choose one speech model and, for **Speakers** mode, one speaker model. Sizes are approximate downloads. SaidBy can also reuse complete models from the local Hugging Face cache.

| Speech model ID | Size | Languages |
| --- | --- | --- |
| `whisper-tiny`, `whisper-base`, `whisper-small`, `whisper-medium` | 78 MB, 148 MB, 486 MB, 1.5 GB | About 100 |
| `whisper-large-v3-turbo` | 1.6 GB | About 100 |
| `whisper-large-v3` | 3.1 GB | About 100 |
| `cohere-transcribe-2`, `cohere-transcribe-2-nano` | 4.3 GB, 916 MB | 14 |

Cohere supports Arabic, Chinese, Dutch, English, French, German, Greek, Italian, Japanese, Korean, Polish, Portuguese, Spanish and Vietnamese.

| Speaker model ID | Size | When to use it |
| --- | --- | --- |
| `pyannote-community-1` | 34 MB | Included in the installers. Accepts a speaker count or a range. Downloading it separately requires accepting the [model terms](https://huggingface.co/pyannote/speaker-diarization-community-1) and using a Hugging Face read token. |
| `nemotron-3-diarization` | 397 MB | Handles up to eight speakers and estimates the count automatically. Available without an account. |

SaidBy reads **audio** in WAV, MP3, FLAC, OGG, Opus, AAC, M4A, WMA and AIFF files. For **video**, it reads the first audio track in MP4, MKV, MOV, AVI, WebM, M4V, WMV and FLV files and keeps timestamps aligned with the video.

## Run from source

From the repository root, use [uv](https://docs.astral.sh/uv/) to install the dependencies and launch the app. The project pins Python 3.13. PyAV includes FFmpeg.

```bash
uv sync
uv run speech-app
```

Use `uv run speech-app --browser` to open the interface in your default browser. For a CUDA source installation on Windows or Linux, use `uv sync --extra cuda` and `uv run --extra cuda speech-app`. Linux currently requires a source installation.

## Command line

The following examples use the same two models throughout. Download them once on a connected machine. Neither download requires a Hugging Face account.

```bash
uv run speech-pipeline models download whisper-large-v3-turbo
uv run speech-pipeline models download nemotron-3-diarization
uv run speech-pipeline models
```

Replace `interview.mp4` with your recording. After setup, `--offline` keeps uv offline as well.

```bash
uv run --offline speech-pipeline process interview.mp4 -w whisper-large-v3-turbo --mode transcribe
uv run --offline speech-pipeline process interview.mp4 -w whisper-large-v3-turbo --mode timestamps -f vtt
uv run --offline speech-pipeline process interview.mp4 -w whisper-large-v3-turbo --mode diarize --diarization-model nemotron-3-diarization -f json
uv run --offline speech-pipeline batch recordings/ -w whisper-large-v3-turbo --mode timestamps
```

Use `--device cpu`, `--device intel` or `--device cuda` to select hardware explicitly. For a CUDA environment, keep `--extra cuda` on the `uv run` command. Add `--start 600 --duration 300` to `process` to transcribe minutes 10–15 while preserving the original timestamps.

The CLI defaults to `diarize` with `whisper-large-v3` and `pyannote-community-1`. Set your own defaults in a `.env` file using [.env.example](.env.example). Run `uv run speech-pipeline process --help` for all options.

## Python API

The Python API uses the same local model folders as the CLI. This example uses the two models downloaded above and writes subtitles with speaker labels.

```python
from speech_pipeline import Config, SpeechPipeline

config = Config(
    mode="diarize",
    asr_model="whisper-large-v3-turbo",
    diarization_model="nemotron-3-diarization",
)
pipeline = SpeechPipeline(config)
try:
    result = pipeline.process("interview.mp4", output_path="interview.srt")
    for segment in result.segments:
        print(f"{segment.start:7.2f}  {segment.speaker}: {segment.text}")
finally:
    pipeline.close()
```

## Development

Run `uv sync --group dev` and `uv run pytest` to test the project. The tests use stand-in models and generate small media files locally.

- [Desktop app](speech_app/) handles the file queue, playback, local history and settings.
- [Speech pipeline](speech_pipeline/) decodes media, transcribes speech and aligns words with speaker turns. Add models in the [catalogue](speech_pipeline/catalog.py) and implement new engines against the [engine interfaces](speech_pipeline/engines/base.py).
- [Packaging guide](packaging/README.md) covers installers, model bundling, signed updates and release testing.
- [Changelog](CHANGELOG.md) records changes between versions.

<details>
<summary>Test coverage and known limits</summary>

The desktop installers have been tested on Windows 11 and Apple Silicon macOS. The Windows GPU measurements come from one laptop with Iris Xe graphics and an RTX 4090 Laptop GPU. Windows 10, Linux and other GPU configurations still need testing. On macOS, the native file chooser and drag and drop still need a manual check.

Whisper and pyannote have been used together on real recordings. Cohere Transcribe 2 Nano has been tested with real weights on short recordings. Tests of the larger Cohere model used randomly initialized weights and do not establish transcription accuracy.

</details>

<details>
<summary>Upgrading from version 0.1</summary>

Download models explicitly before first use. The older `--whisper-model large-v3` option and `WHISPER_MODEL` setting still work. Replace `pyannote/speaker-diarization-3.1` with `pyannote-community-1`. The CLI uses `HUGGINGFACE_TOKEN` only to download gated models.

Batch processing now handles each recording as a whole to keep speaker labels consistent within the file. The CLI ignores `--chunk-length` and rounds subtitle times to the nearest millisecond.

</details>

## Licence

SaidBy is available under the [MIT licence](LICENSE). The models and bundled libraries have their own licences. See [third-party notices](speech_app/THIRD_PARTY_NOTICES.md) for credits and terms.
