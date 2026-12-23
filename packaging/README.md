# Building the installers

The installers contain everything: Python, the libraries, the FFmpeg inside
PyAV and the interface. People who install the app need no terminal, no
FFmpeg and no Hugging Face account, unless they choose a model that asks for
one.

| Platform | Command | Result |
|---|---|---|
| macOS (Apple Silicon) | `./packaging/build_macos.sh` | `dist/…-macos-arm64.dmg` |
| Windows | `powershell -ExecutionPolicy Bypass -File packaging\build_windows.ps1` | `dist\…-windows-setup.exe` |

Each build runs on its own platform. On GitHub, `release.yml` builds the
two installers in parallel and publishes both in a single release.

The Windows build needs [uv](https://docs.astral.sh/uv/),
[Inno Setup 6](https://jrsoftware.org/isinfo.php) and the speaker model (see
"Shipping models inside the app"). It takes about ten minutes. The installer has
processor-only PyTorch and is for every PC; the app fetches the NVIDIA build itself.

## Publishing a release

Pushing any tag runs the tests on macOS and Windows. A release tag such as
`v0.3.0` also builds and signs both updates. Installed copies find them under
*About > Check for updates*.

**Once**, add two secrets under *Settings > Secrets and variables > Actions*:

| Secret | What it is |
|---|---|
| `SPARKLE_PRIVATE_KEY` | SaidBy's private Sparkle key, a base64-encoded 32-byte Ed25519 seed. Both platforms use the same key. **Keep it for every release.** Installed copies only trust the public key they were built with. |
| `HF_TOKEN` | A read-only Hugging Face token of an account that has accepted the [terms of the speaker model](https://huggingface.co/pyannote/speaker-diarization-community-1). GitHub has no copy of the model, and the build stops without it. |

**For every release:**

1. Set the new version in `speech_pipeline/__init__.py` and `pyproject.toml`, and run `uv lock`.
2. Add an entry at the top of `CHANGELOG.md`, headed `## v0.4.0 — 2027-01-31`. The notes appear on GitHub and in the Mac update window.
3. Commit, check with `python3 packaging/release.py v0.4.0`, then tag and push:

```bash
git tag v0.4.0
```

```bash
git push origin v0.4.0
```

Before the builds, the workflow checks the tag, versions, notes and secrets.
It derives the public key and verifies the previous release's signed Mac feed
with that key. The build jobs receive only the public update key. Both must
start the packaged app and find the bundled speaker model. The Windows job
also checks the installer's file version.

The last job runs `sign_release.sh` on macOS. It checks the two downloads
against their feeds and signatures, uploads all four files to a draft, then
publishes it. A failed upload leaves a draft. Re-run the workflow if the
failure was temporary. Use a new version for a code change.

Once the workflow is on the default branch, *Actions > Release > Run workflow*
builds, signs and checks the files without publishing. Download the `release`
artifact from the run.

## In-app updates

Set `SPARKLE_PUBLIC_KEY` to the base64-encoded 32-byte public key before
building locally to include the updater. Keep the private key off build
machines. With no public key, from source or in a web browser, the About
button opens the [releases page](https://github.com/daiyk/SaidBy/releases).
Neither updater loads until someone presses *Check for updates*.

Every release needs both feeds at `https://github.com/daiyk/SaidBy/releases/latest/download/`.

| Platform | Feed | Download |
|---|---|---|
| macOS | `appcast.xml` | `SaidBy-<version>-macos-arm64.dmg` |
| Windows | `appcast-windows.xml` | `SaidBy-<version>-windows-setup.exe` |

[Sparkle](https://sparkle-project.org) signs the Mac feed and disk image.
Keep the signed XML unchanged. [WinSparkle](https://winsparkle.org) would
treat a disk image without a platform marker as a Windows update. Its own
feed has a single `windows-x64` item and no HTML release notes. HTTPS and
GitHub protect that feed. WinSparkle checks the installer's Ed25519 signature,
and SaidBy requires the signed file version to be newer than the running app.
Keep the installer smaller than 2 GiB so WinSparkle can verify it.

`winsparkle.py` checks the SHA-256 of the 0.9.4 archive and stages the x64
DLL, its licences and `build/update.json`. Settings stay in memory, with
automatic checks disabled. After the user confirms the download and installation,
SaidBy waits for transcriptions and downloads, closes its window, then starts
Setup with `/SILENT /NOCANCEL /NORESTART /UPDATE=1`. These options are fixed
in the app. Setup waits up to 30 seconds for SaidBy to exit, warns if another
copy is open and reopens the new app after installation. The next launch
removes the temporary installer using `update-download.txt` in the app data
folder. If Setup is still running, cleanup retries on a later launch.

### Trying an update locally on Windows

1. Use `bin/winsparkle-tool.exe` from the WinSparkle 0.9.4 archive in a
   private test folder. Run `winsparkle-tool.exe generate-key -f trial.key`.
   Use its printed public key as `SPARKLE_PUBLIC_KEY` for both test versions.
2. Give the test installer its own Inno Setup AppId and target folder. Disable
   shortcuts and cleanup of the old shortcuts. Use a separate
   `SPEECH_APP_DATA_DIR` for the trial.
3. Sign the newer installer with `winsparkle-tool.exe sign -f trial.key <installer.exe>`.
   Pass the installer path, version, local server URL and printed signature to
   `windows_feed` in `packaging/appcast.py`. Serve only the installer and XML
   on `127.0.0.1`. Keep the test key outside that folder.
4. Point the older test copy's `_internal/speech_app/update.json` at the local
   `appcast-windows.xml`. Check the current version, a bad signature and an older
   signed installer advertised as newer before trying the upgrade. Repeat with
   a transcription in progress and with a second copy open.

See [the Windows update plan](../specs/windows-updates.md) for the expected results.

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
* On Windows 11, an isolated 0.3.0 build checked a local feed on request, verified
  a test signature, installed 0.3.1 and reopened. A second run finished a real
  transcription before closing. Setup warned after 30 seconds with another copy
  running. WinSparkle reported the current version and rejected a bad signature.
  SaidBy rejected a signed 0.2.9 installer advertised as 9.0.0. A build without
  a public key offered the download page even with a cached DLL in the build folder.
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
* Windows may show a SmartScreen warning. The Ed25519 signature checked by
  WinSparkle is separate from a Windows Authenticode signature. The current
  installer and WinSparkle DLL have no Authenticode signature.

## Licences

`collect_licenses.py` gathers the licence text of every library into the
packaged app's About page. The FFmpeg inside PyAV includes GPL-licensed
encoders (x264, x265); this project is MIT-licensed and open source, which is
compatible with shipping it, as long as the notices stay in place. A
closed-source build would need PyAV built without those encoders.
