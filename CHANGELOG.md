# Changelog

Each version's notes appear on GitHub and in the Mac update window.

## v0.3.0 — 2026-12-22

- On Windows and Mac, choose **About > Check for updates** to get a new version. SaidBy only checks when you ask and verifies the download's signature before installing it.
- Updates wait for transcriptions and downloads to finish. SaidBy reopens with your transcripts, settings and downloaded models in place.
- The app can now be built for Windows, with an optional add-on that uses NVIDIA graphics cards.
- On Windows, the app uses the graphics built into Intel processors when they look faster than the processor. With Whisper large-v3 turbo and pyannote on an Iris Xe, a transcript with speakers takes less than half the time. There is nothing to install.
- **Graphics acceleration** in the settings shows the graphics hardware of your computer and lets you choose what every transcript runs on. *Run on* under *More options* now changes only the next one.
- Finding the speakers with pyannote takes about a third of the time on the processor, and less than half on an NVIDIA card, with the same result.
- Whisper no longer adds words after the end of a recording, and Whisper large-v3 gets caught in repetitions far less. Such recordings are also finished much sooner.
- Closing the app stops a running model download. It continues from there the next time.
- The "Drop to add" message no longer stays on the screen after dropping files.
- The app is now called **SaidBy**. Your transcripts, settings and downloaded models stay as they are.
- A new icon: a transcript in which two speakers take turns. The app, its window, its installers and the sidebar all show the same one.
