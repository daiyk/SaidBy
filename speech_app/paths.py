"""Where the app keeps its files."""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import List

from . import APP_ID

DATA_DIR_ENV = "SPEECH_APP_DATA_DIR"


def resource_dir() -> Path:
    """Folder holding the files shipped with the app (interface, notices)."""
    bundle = getattr(sys, "_MEIPASS", None)  # set inside the packaged app
    if bundle:
        return Path(bundle) / "speech_app"
    return Path(__file__).resolve().parent


def web_dir() -> Path:
    return resource_dir() / "web"


def bundled_model_dirs() -> List[Path]:
    """Folders of models shipped inside the installer, if any."""
    candidates = [resource_dir().parent / "bundled_models"]
    if not getattr(sys, "frozen", False):
        # Running from the source: what packaging/bundle_models.py prepared.
        candidates.append(Path(__file__).resolve().parent.parent / "build" / "bundled_models")
    extra = os.environ.get("SPEECH_PIPELINE_BUNDLED_MODELS", "")
    candidates.extend(Path(item) for item in extra.split(os.pathsep) if item)
    return [path for path in candidates if path.is_dir()]


def nvidia_info_file() -> Path:
    """Describes the NVIDIA add-on of this version, if it has one."""
    name = "nvidia_addon.json"  # written by packaging/nvidia_addon.py
    if getattr(sys, "frozen", False):
        return resource_dir() / name
    return Path(__file__).resolve().parent.parent / "build" / name


def data_dir() -> Path:
    """Per-user folder for settings, history and downloaded models."""
    override = os.environ.get(DATA_DIR_ENV)
    if override:
        base = Path(override).expanduser()
    elif sys.platform == "darwin":
        base = Path.home() / "Library" / "Application Support" / APP_ID
    elif sys.platform == "win32":
        root = os.environ.get("LOCALAPPDATA") or str(Path.home() / "AppData" / "Local")
        base = Path(root) / APP_ID
    else:
        root = os.environ.get("XDG_DATA_HOME") or str(Path.home() / ".local" / "share")
        base = Path(root) / APP_ID
    base.mkdir(parents=True, exist_ok=True)
    return base


def models_dir() -> Path:
    return data_dir() / "models"


def nvidia_dir() -> Path:
    return data_dir() / "nvidia-add-on"


def history_dir() -> Path:
    path = data_dir() / "history"
    path.mkdir(parents=True, exist_ok=True)
    return path


def uploads_dir() -> Path:
    path = data_dir() / "uploads"
    path.mkdir(parents=True, exist_ok=True)
    return path


def settings_file() -> Path:
    return data_dir() / "settings.json"


def log_file() -> Path:
    return data_dir() / "app.log"
