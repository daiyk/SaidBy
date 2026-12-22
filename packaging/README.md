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
Mac. On GitHub, `release.yml` builds and publishes the macOS app (see below), and
`build-installers.yml` builds the Windows installers when started by hand.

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
* Windows and Linux: the scripts are written but have **not** been run yet.
  Expect to fix small things on the first build.
  The plan for Windows and NVIDIA cards is in `specs/windows-nvidia.md`.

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
