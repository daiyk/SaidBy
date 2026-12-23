# Windows app and NVIDIA add-on: plan and handover

Written on 2026-12-22, to continue the work on a Windows PC with an NVIDIA card.

**Steps 1 to 3 are done** (2026-12-22, Windows 11, RTX 4090 Laptop GPU). How it works now is described in `packaging/README.md`, "The NVIDIA add-on". The rest of this file is the plan as it was written.

What came out differently:

- torch did not have to leave PyInstaller's archive. Putting the add-on's folder first on `sys.path` is enough.
- The processor build of `torchaudio` works with CUDA torch, so the add-on is one package.
- One transcription with Whisper large-v3 turbo and pyannote takes 4.2 GB of the card's memory. The add-on is therefore offered from 6 GB.
- `uv.lock` gave the installer build the CUDA package even without the `cuda` extra. `pyproject.toml` now declares the two as conflicting.

Still open:

- **RTX 50 series.** The `cu126` build does not support it, and PyTorch 2.14.1 has only CUDA 13 builds beyond that, while CTranslate2 4.9 needs the CUDA 12 libraries. Either wait for a CTranslate2 with CUDA 13, or add NVIDIA's CUDA 12 libraries to the add-on for Whisper.
- In-app updates on Windows through WinSparkle.
- `.github/workflows/build-installers.yml` has never run.

## Where things stood

- The macOS app updates itself through Sparkle, and a pushed version tag releases it (`packaging/README.md`). The update was tested with a local feed; the GitHub workflow has not run yet.
- The Windows scripts (`packaging/build_windows.ps1`, `packaging/installer.iss`, `.github/workflows/build-installers.yml`) are written but have **never been run**.
- The app has never run on Windows or on an NVIDIA card.
- `speech_pipeline/devices.py` already prefers `cuda` when torch reports it, and the engines have CUDA settings.

## Decisions

- One Windows installer for everyone, with processor-only PyTorch. The separate `-Cuda` installer goes away once the add-on works.
- NVIDIA support is an optional add-on that the app offers and downloads itself. Intel and AMD graphics are out of scope for now. (Intel graphics came later: see `intel-gpu.md`.)
- The speaker model is always inside the installer. Users never download it by hand.
- The app goes online only when the user asks for it.
- In-app updates on Windows come later, through WinSparkle, with the same feed format and key as macOS. Until then the About page links to the releases.

## Setting up the PC

Needs git, [uv](https://docs.astral.sh/uv/) and [Inno Setup 6](https://jrsoftware.org/isinfo.php).

```powershell
git clone -b desktop-app https://github.com/daiyk/Speech-Speaker-Recognition.git
```

```powershell
uv sync --group dev
```

```powershell
uv run pytest
```

The speaker model is not in git. Copy the folder `packaging/bundled_models/` from the Mac, or see "Shipping models inside the app" in `packaging/README.md`.

## Step 1: the standard Windows app

1. Run the tests, then the app from the source (`uv run speech-app`).
2. Build: `powershell -ExecutionPolicy Bypass -File packaging\build_windows.ps1`. The script only checks for failure after some of its commands, so read its output.
3. Install it and check: the window opens; the file chooser; dropping several files and a folder; a model download; a transcription with speakers; quitting while a job runs; uninstalling keeps `%LOCALAPPDATA%\SpeechSpeakerRecognition`.

## Step 2: prove that PyTorch can be swapped

This is the main risk, so do it before any interface work.

The packaged app contains processor-only PyTorch. The idea: keep `torch` out of PyInstaller's archive, as an ordinary folder, and let the app choose at startup between that folder and the add-on's, before anything imports torch.

- `speech_pipeline/engines/faster_whisper_asr.py` imports torch first on Windows, because the CUDA build of torch brings the CUDA libraries that CTranslate2 needs. The add-on has to keep that working.
- `torchaudio` also has a CUDA build (1.5 MB). Find out whether the processor build works with CUDA torch, or whether it belongs in the add-on.
- Check pyannote and Whisper separately: they reach the card in different ways.

If the swap cannot be made reliable, the fallback is a separate NVIDIA installer. It may exceed GitHub's 2 GB limit for one release file.

## Step 3: the add-on

**Source.** The official PyTorch package, from PyTorch's own server, so nothing has to be hosted. Checked on 2026-12-22:

- `torch-2.14.1+cu126-cp313-cp313-win_amd64.whl`, 2,602,769,784 bytes; the server supports resuming.
- Its address and SHA-256 are in `uv.lock`. Take them from there at build time, so that they cannot drift from the PyTorch version in the app. The Python version has to match as well.

**Detection.** Must work offline and without importing torch, for example through `nvcuda.dll`, which comes with the NVIDIA driver. Look up which cards and which driver version this CUDA build needs, and offer the add-on only when both fit. With an old driver, say so instead.

**Download.** Like the model downloads: a separate process (`speech_pipeline/download.py`), progress, cancel, resume. Check the free disk space first and the SHA-256 before unpacking. Unpack next to the final folder and rename at the end, so that a half-finished add-on is never used.

**Location.** `%LOCALAPPDATA%\SpeechSpeakerRecognition\`, outside the app's folder, in a folder named after the PyTorch version. It then survives app updates; when an update changes the PyTorch version, the old add-on is ignored and the app offers the new one.

**Interface.** Ask once when a supported card is found, with the download size. Remember a "no". Settings can install and remove it at any time. It takes effect after a restart.

**Failure.** If the add-on does not load or the card cannot be used, the app starts with the built-in PyTorch and says why.

## Done when

- A clean PC without an NVIDIA card never sees the offer and works as before.
- On the NVIDIA PC, one click and a restart give a faster transcription with speakers, for both the speech and the speaker model.
- Cancelling the download, a damaged file, a full disk and removing the add-on all leave a working app.
- Detection, download and folder selection have tests that run without a card.
