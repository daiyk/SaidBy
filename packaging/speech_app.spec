# PyInstaller recipe for the desktop app.
#
#   uv sync --group packaging
#   uv run pyinstaller packaging/speech_app.spec --noconfirm
#
# The result is a folder (and on macOS an .app) under dist/ that contains
# Python, every library, the FFmpeg inside PyAV and the interface files, so
# the user installs nothing else. Use the build scripts next to this file to
# also produce the installer.

import os
import re
import sys
from pathlib import Path

from PyInstaller.utils.hooks import (
    collect_all, collect_submodules, copy_metadata, get_package_paths,
)

ROOT = Path(SPECPATH).parent
APP_NAME = "SaidBy"
VERSION = re.search(
    r'^__version__ = "([^"]+)"$',
    (ROOT / "speech_pipeline" / "__init__.py").read_text(encoding="utf-8"),
    re.MULTILINE,
).group(1)

datas, binaries, hiddenimports = [], [], []

# Libraries without a ready-made PyInstaller hook: take them whole. They load
# parts of themselves by name, or ship data files and native libraries.
for package in (
    "pyannote.audio",
    "pyannote.core",
    "pyannote.pipeline",
    "pyannote.database",
    "pyannote.metrics",
    "asteroid_filterbanks",
    "pytorch_metric_learning",
    "faster_whisper",
    "ctranslate2",
    "torchcodec",
    "tokenizers",
    "safetensors",
    "huggingface_hub",
    "kernels",  # used by transformers; reads a data file of its own at import
):
    found = collect_all(package)
    datas += found[0]
    binaries += found[1]
    hiddenimports += found[2]

# transformers imports each model's code by name when it is first used, so the
# analysis cannot see it. Only the models the app offers are included.
for module in (
    "transformers.models.auto",
    "transformers.models.cohere_asr",
    "transformers.models.cohere_asr_v2",
    "transformers.models.nemotron3_diarization",
    "transformers.models.nemotron_asr_streaming",
    "transformers.generation",
):
    hiddenimports += collect_submodules(module)

hiddenimports += [
    "speech_pipeline.engines.faster_whisper_asr",
    "speech_pipeline.engines.cohere_asr",
    "speech_pipeline.engines.pyannote_diar",
    "speech_pipeline.engines.nemotron_diar",
    "speech_pipeline.download",
]

# OpenVINO finds its libraries in its own folder. The app only uses the part for Intel
# graphics; the parts for other hardware and other file formats are 190 MB more.
if sys.platform != "darwin":
    for file in (Path(get_package_paths("openvino")[1]) / "libs").iterdir():
        if re.match(r"(lib)?(openvino|openvino_intel_gpu_plugin|tbb\w*)\.(dll|so)", file.name):
            binaries.append((str(file), "openvino/libs"))
        elif file.name == "cache.json":  # the fastest settings for each kind of graphics
            datas.append((str(file), "openvino/libs"))

# Libraries that check each other's versions through their metadata.
for distribution in ("torch", "torchaudio", "transformers", "tokenizers", "huggingface-hub",
                     "pyannote.audio", "lightning", "pytorch-lightning", "numpy", "tqdm",
                     "regex", "requests", "packaging", "filelock", "safetensors", "pyyaml"):
    try:
        datas += copy_metadata(distribution)
    except Exception:
        pass

# The app's own files.
datas += [
    (str(ROOT / "speech_app" / "web"), "speech_app/web"),
    (str(ROOT / "speech_pipeline" / "assets"), "speech_pipeline/assets"),
    (str(ROOT / "speech_app" / "THIRD_PARTY_NOTICES.md"), "speech_app"),
]
# Full licence texts, written by packaging/collect_licenses.py.
licenses = ROOT / "build" / "THIRD_PARTY_NOTICES.md"
if licenses.is_file():
    datas[-1] = (str(licenses), "speech_app")
# Which NVIDIA package belongs to this app, written by packaging/nvidia_addon.py.
# The app itself contains the processor-only torch. The add-on works without any
# change here: its folder goes first on the import path, before the packaged
# torch (speech_app/nvidia.py).
addon = ROOT / "build" / "nvidia_addon.json"
if sys.platform == "win32" and addon.is_file():
    datas.append((str(addon), "speech_app"))
# Only keyed Windows builds ship WinSparkle, even if a previous build cached it.
if sys.platform == "win32" and os.environ.get("SPARKLE_PUBLIC_KEY"):
    datas.append((str(ROOT / "build" / "update.json"), "speech_app"))
    for name in ("WinSparkle.dll", "COPYING", "COPYING.expat"):
        datas.append((str(ROOT / "build" / "WinSparkle" / name), "speech_app/WinSparkle"))
# Models to ship inside the app, prepared by packaging/bundle_models.py.
bundled = ROOT / "build" / "bundled_models"
if bundled.is_dir() and any(bundled.iterdir()):
    datas.append((str(bundled), "bundled_models"))

icon = {
    "darwin": ROOT / "build" / "icon.icns",
    "win32": ROOT / "build" / "icon.ico",
}.get(sys.platform)
icon = str(icon) if icon and icon.is_file() else None

analysis = Analysis(
    [str(ROOT / "packaging" / "launcher.py")],
    pathex=[str(ROOT)],
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    excludes=[
        # Pulled in by the libraries above for features the app never uses.
        "tkinter", "matplotlib", "IPython", "notebook", "jupyter", "pytest",
        "tensorboard", "tensorflow", "jax", "flax", "torchvision", "datasets",
        "mypy",
        # Reports usage. OpenVINO works without it (speech_pipeline/privacy.py).
        "openvino_telemetry",
    ],
    noarchive=False,
)
archive = PYZ(analysis.pure)

executable = EXE(
    archive,
    analysis.scripts,
    [],
    exclude_binaries=True,
    name=APP_NAME,
    console=False,  # a window, not a terminal
    icon=icon,
    # Compressing native libraries saves little and breaks code signing.
    upx=False,
)
folder = COLLECT(executable, analysis.binaries, analysis.datas, name=APP_NAME, upx=False)

if sys.platform == "darwin":
    app = BUNDLE(
        folder,
        name=f"{APP_NAME}.app",
        icon=icon,
        bundle_identifier="io.github.daiyk.speech-speaker-recognition",
        version=VERSION,
        info_plist={
            "CFBundleDisplayName": APP_NAME,
            "CFBundleShortVersionString": VERSION,
            "CFBundleVersion": VERSION,  # what the updater compares
            "NSHighResolutionCapable": True,
            "LSMinimumSystemVersion": "13.0",
            "LSApplicationCategoryType": "public.app-category.productivity",
            "NSRequiresAquaSystemAppearance": False,
            # Never slow the app down while its window is covered.
            "LSAppNapIsDisabled": True,
        },
    )
