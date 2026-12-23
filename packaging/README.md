# Building the installers

The installers contain everything: Python, the libraries, the FFmpeg inside
PyAV and the interface. People who install the app need no terminal, no
FFmpeg and no Hugging Face account, unless they choose a model that asks for
one.

| Platform | Command | Result |
|---|---|---|
| macOS (Apple Silicon) | `./packaging/build_macos.sh` | `dist/…-macos-arm64.dmg` |
| Windows | `powershell -ExecutionPolicy Bypass -File packaging\build_windows.ps1` | `dist\…-windows-setup.exe` |

Each build runs on its own platform: a Windows installer cannot be built on a
Mac. On GitHub, `release.yml` builds and publishes the macOS app (see below), and
`build-installers.yml` builds the Windows installer when started by hand.

The Windows build needs [uv](https://docs.astral.sh/uv/),
[Inno Setup 6](https://jrsoftware.org/isinfo.php) and the speaker model (see
"Shipping models inside the app"). It takes about ten minutes. The installer has
processor-only PyTorch and is for every PC; the app fetches the NVIDIA build itself.

## Publishing a release

Pushing any tag runs the tests on GitHub. A tag such as `v0.3.0` is then built,
signed and published, and installed Macs find it under *About > Check for
updates*. If any step fails, nothing is published.

**Once**, add two secrets under *Settings > Secrets and variables > Actions*:

| Secret | What it is |
|---|---|
| `SPARKLE_PRIVATE_KEY` | The private Sparkle key, a base64-encoded 32-byte seed. One key can serve several apps, but every repository needs its own copy of the secret. **Never change it after the first release**: installed copies only trust the key they were built with. |
| `HF_TOKEN` | A read-only Hugging Face token of an account that has accepted the [terms of the speaker model](https://huggingface.co/pyannote/speaker-diarization-community-1). GitHub has no copy of the model, and the build stops without it. |

**For every release:**

1. Set the new version in `speech_pipeline/__init__.py` and `pyproject.toml`, and run `uv lock`.
2. Add an entry at the top of `CHANGELOG.md`, headed `## v0.4.0 — 2027-01-31`. People see it in the update window.
3. Commit, check with `python3 packaging/release.py v0.4.0`, then tag and push:

```bash
git tag v0.4.0
```

```bash
git push origin v0.4.0
```

The run first checks the secrets, that these versions agree, and that the tag is
newer than the last release. If a run fails for a reason outside the code, re-run
it from the Actions tab. If the code has to change, use a new version.

Once the workflow is on the `main` branch, *Actions > Release > Run workflow* does
everything except publishing and attaches the result to the run.

## In-app updates

The macOS app contains [Sparkle](https://sparkle-project.org). `build_macos.sh`
adds it when `SPARKLE_PUBLIC_KEY` is set; without it, and on Windows and Linux,
the About page links to the releases instead. The app reads `appcast.xml` from
the latest release, so every release needs that file next to its disk image.
Automatic checks are off: the app goes online only when someone presses the
button. Each update downloads the whole disk image.

## The NVIDIA add-on

The add-on is PyTorch's own CUDA package for Windows, downloaded by the app from
PyTorch's server, so there is nothing to host. `nvidia_addon.py` runs during the
build and writes `build/nvidia_addon.json` into the app: the address and SHA-256
from `uv.lock`, the sizes, and which cards and drivers fit. The app puts the unpacked
folder first on Python's path before anything imports torch; the processor-only
torch inside the app stays where it is and is used whenever the add-on is not.

It lives in `%LOCALAPPDATA%\SpeechSpeakerRecognition\nvidia-add-on`, in a folder
named after the versions of PyTorch and Python. When an update of the app changes
either, the old folder is ignored and the app offers the new add-on.

**When PyTorch changes in `pyproject.toml`**, run `uv lock` and build. If the CUDA
build changes too (now `cu126`), the build stops until its requirements are added to
`CUDA_BUILDS` in `nvidia_addon.py`. CTranslate2, which runs Whisper, brings no CUDA
libraries and uses those of the add-on, so both need the same major CUDA version.
CTranslate2 4.9 needs CUDA 12. PyTorch 2.14.1 supports the RTX 50 series only in its
CUDA 13 builds, so the add-on does not cover those cards yet.

`pyproject.toml` declares the `cuda` extra and the `packaging` group as conflicting.
Without that, `uv.lock` gives the installer build the 2.6 GB CUDA package as well.

## Intel graphics

The Windows app contains the part of [OpenVINO](https://github.com/openvinotoolkit/openvino)
that runs networks on Intel graphics, about 70 MB. `speech_app.spec` picks its files by
name, because the parts for other hardware and other file formats are 190 MB more. The
graphics driver itself comes with Windows or from Intel, so there is nothing to download.
The app starts itself with `--intel-helper` for everything that touches the graphics; why,
and what it gains, is in [specs/intel-gpu.md](../specs/intel-gpu.md).

`openvino_telemetry`, which OpenVINO's package brings along and which reports usage to
Google, is left out on purpose. After an update of OpenVINO, try a built app on a
PC with Intel graphics: *Settings > Graphics acceleration* must offer them, and a short transcript with speakers
(Whisper small or larger, and pyannote) must finish there without a note that a model
runs on the processor.

## What has been tried

* macOS: the app bundle (973 MB) and the disk image (368 MB) were built on
  an Apple M5 Max (macOS 27). Inside the packaged app, the bundled pyannote
  model with Whisper large-v3 on a real interview, a
  model download and the Apple GPU option were run, and the native window
  opened and loaded the interface.
* macOS updates: a packaged copy marked 0.2.9 found version 0.3.0 in a local
  feed, waited for a running transcription, installed it and restarted. A feed
  changed after signing was refused. The GitHub workflow has not run yet.
* Not tried on macOS: installing from the disk image by hand, and clicking
  through the native window (file chooser, drag and drop).
* Windows: the installer (290 MB, 1 GB installed) was built and used on Windows 11
  with an RTX 4090 Laptop GPU. Tried in the installed app: the window, the file
  chooser with one file, dropping files and a folder (sent by a script, not dragged
  from Explorer by hand), a model download, transcripts with speakers, closing during
  a job and a download, installing over an older copy, and uninstalling, which keeps
  the user's data.
* NVIDIA add-on, also in the installed app: offer, installation, restart, use by both
  models, removal. 3:13 minutes of speech with Whisper large-v3 turbo and pyannote
  took 165 s on the processor and 8 s on the card (16 to 55 s the first time after a
  start). Run from the source, a cancelled and a damaged download and three kinds of
  broken add-on left a working app. A full disk was only simulated in the tests.
* Intel graphics: with the packaged app folder (1.1 GB; not installed through a new
  installer) on the same laptop's Iris Xe. A transcript with speakers used the graphics for
  both models, and closing the app during a job left no error window and no process behind.
* Not tried on Windows: the GitHub workflow, Windows 10, a PC that really has no
  NVIDIA card (the card was hidden from the driver instead), and any other card.
* Linux: there is no build script, and nothing has been built yet.

## Shipping models inside the app

A model in `packaging/bundled_models/` is packed into the app, shown as
"Included with the app", and needs no download and no account. The speaker
model `pyannote-community-1` (33 MB) is meant to be shipped this way, because
downloading it asks for a Hugging Face account. Get it once with your own:

1. Accept the terms at https://huggingface.co/pyannote/speaker-diarization-community-1
2. In `packaging/bundled_models/`, run
   `git clone https://huggingface.co/pyannote/speaker-diarization-community-1`
   (needs Git LFS), or copy the model's folder from the app's models folder.

The folder may be named after the model id or after the repository. The build
runs `bundle_models.py`, which copies only the files the app needs to
`build/bundled_models/` (never a clone's `.git`) and stops if any are missing.
Run it by hand to use the same models when starting the app from the source.

`bundled_models/` is ignored by git, so a build on another machine has
no bundled model unless you put it there. `fetch_speaker_model.sh` does that with
a Hugging Face token; the GitHub workflows use it.

The licence, CC BY 4.0, allows redistribution with credit. The About page and
`THIRD_PARTY_NOTICES.md` carry it; keep them.

## Signing

Unsigned apps work, but the system warns the first time:

* macOS: after the first attempt, choose System Settings > Privacy & Security >
  Open Anyway. To avoid the warning, sign and
  notarise with an Apple Developer ID (`SIGN_IDENTITY=… ./packaging/build_macos.sh`,
  then `xcrun notarytool`).
* Windows: SmartScreen shows "Windows protected your PC"; choose More info,
  Run anyway. A code-signing certificate removes it.

## Licences

`collect_licenses.py` gathers the licence text of every library into the
packaged app's About page. The FFmpeg inside PyAV includes GPL-licensed
encoders (x264, x265); this project is MIT-licensed and open source, which is
compatible with shipping it, as long as the notices stay in place. A
closed-source build would need PyAV built without those encoders.
