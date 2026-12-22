# Building the installers

The installers contain everything: Python, the libraries, the FFmpeg inside
PyAV and the interface. People who install the app need no terminal, no
FFmpeg and no Hugging Face account, unless they choose a model that asks for
one.

| Platform | Command | Result |
|---|---|---|
| macOS (Apple Silicon) | `./packaging/build_macos.sh` | `dist/…-macos-arm64.dmg` |
| Windows, CPU | `powershell -ExecutionPolicy Bypass -File packaging\build_windows.ps1` | `dist\…-windows-setup.exe` |
| Windows, NVIDIA | the same with `-Cuda` | `dist\…-windows-nvidia-setup.exe` |

Each build runs on its own platform: a Windows installer cannot be built on a
Mac. `.github/workflows/build-installers.yml` runs all of them on GitHub when
started by hand.

## What has been tried

* macOS: the app bundle (973 MB) and the disk image (368 MB) were built on
  an Apple M5 Max (macOS 27). Inside the packaged app, the bundled pyannote
  model with Whisper large-v3 on a real interview, a
  model download and the Apple GPU option were run, and the native window
  opened and loaded the interface.
* Not tried on macOS: installing from the disk image by hand, and clicking
  through the native window (file chooser, drag and drop).
* Windows and Linux: the scripts are written but have **not** been run yet.
  Expect to fix small things on the first build.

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

`bundled_models/` is ignored by git, so a build on another machine, the
GitHub workflow included, has no bundled model unless you put it there.

The licence, CC BY 4.0, allows redistribution with credit. The About page and
`THIRD_PARTY_NOTICES.md` carry it; keep them.

## Signing

Unsigned apps work, but the system warns the first time:

* macOS: right-click the app and choose Open. To avoid the warning, sign and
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
