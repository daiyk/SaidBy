"""Where models live on disk, and how they get there.

A model is a plain folder ``<models dir>/<model id>/`` holding the files of
its Hugging Face repository. Plain folders need no symlinks (which Windows
users often cannot create), are easy to delete, and can be shipped inside an
installer. Three places are searched, in this order:

1. folders bundled with the app (read only),
2. the user's models folder, where downloads go,
3. the machine's Hugging Face cache, so a model fetched by another tool is
   not downloaded a second time.

Downloads run in a separate process (``speech_pipeline.download``): it is the
only code that goes online, and stopping it cancels the download.
"""

from __future__ import annotations

import fnmatch
import json
import logging
import os
import shutil
import subprocess
import sys
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional

from . import catalog, privacy
from .catalog import ModelSpec

logger = logging.getLogger(__name__)

MARKER = ".installed.json"
MODELS_DIR_ENV = "SPEECH_PIPELINE_MODELS_DIR"
BUNDLED_DIR_ENV = "SPEECH_PIPELINE_BUNDLED_MODELS"


def default_models_dir() -> Path:
    override = os.environ.get(MODELS_DIR_ENV)
    if override:
        return Path(override).expanduser()
    if sys.platform == "darwin":
        base = Path.home() / "Library" / "Application Support"
    elif sys.platform == "win32":
        base = Path(os.environ.get("LOCALAPPDATA") or Path.home() / "AppData" / "Local")
    else:
        base = Path(os.environ.get("XDG_DATA_HOME") or Path.home() / ".local" / "share")
    return base / "SpeechSpeakerRecognition" / "models"


def _hf_cache_dir() -> Path:
    if os.environ.get("HF_HUB_CACHE"):
        return Path(os.environ["HF_HUB_CACHE"]).expanduser()
    home = os.environ.get("HF_HOME") or Path.home() / ".cache" / "huggingface"
    return Path(home).expanduser() / "hub"


def _has_files(folder: Path, required: Iterable[str]) -> bool:
    return folder.is_dir() and all((folder / name).is_file() for name in required)


def _folder_size(folder: Path) -> int:
    total = 0
    for root, _dirs, files in os.walk(folder):
        for name in files:
            try:
                # stat follows symlinks, which is what a cache snapshot is made of
                total += os.stat(os.path.join(root, name)).st_size
            except OSError:
                pass
    return total


@dataclass(frozen=True)
class Installed:
    """A model found on disk."""

    spec: ModelSpec
    path: Path
    source: str  # "bundled", "downloaded" or "cache"

    @property
    def removable(self) -> bool:
        return self.source == "downloaded"


class ModelNotInstalled(RuntimeError):
    def __init__(self, spec: ModelSpec):
        super().__init__(
            f"The model '{spec.name}' is not on this computer yet. Download it first "
            f"(in the app: Models; on the command line: "
            f"speech-pipeline models download {spec.id})."
        )
        self.spec = spec


class DownloadError(RuntimeError):
    pass


class DownloadCancelled(DownloadError):
    pass


def _friendly_download_error(spec: ModelSpec, message: str) -> str:
    lowered = message.lower()
    if any(word in lowered for word in ("gated", "401", "403", "restricted", "awaiting")):
        return (
            f"Hugging Face refused the download of {spec.name}. Accept the model's terms "
            f"at https://huggingface.co/{spec.repo} and enter a valid access token."
        )
    if any(
        word in lowered for word in ("connection", "resolve", "timed out", "offline", "network")
    ):
        return (
            f"Could not reach Hugging Face to download {spec.name}. Check the internet connection."
        )
    if "no space" in lowered:
        return f"Not enough disk space to download {spec.name}."
    return f"Downloading {spec.name} failed: {message}"


class ModelStore:
    """Finds, downloads and removes models."""

    def __init__(
        self,
        models_dir: Optional[Path] = None,
        bundled_dirs: Optional[Iterable[Path]] = None,
        use_hf_cache: bool = True,
    ):
        self.models_dir = Path(models_dir) if models_dir else default_models_dir()
        if bundled_dirs is None:
            env = os.environ.get(BUNDLED_DIR_ENV)
            bundled_dirs = [Path(p) for p in env.split(os.pathsep) if p] if env else []
        self.bundled_dirs: List[Path] = [Path(p) for p in bundled_dirs]
        self.use_hf_cache = use_hf_cache

    # -- lookup ---------------------------------------------------------------

    def _download_dir(self, spec: ModelSpec) -> Path:
        return self.models_dir / spec.id

    def _cached_snapshot(self, spec: ModelSpec) -> Optional[Path]:
        snapshots = _hf_cache_dir() / f"models--{spec.repo.replace('/', '--')}" / "snapshots"
        if not snapshots.is_dir():
            return None
        candidates = sorted(snapshots.iterdir(), key=lambda p: p.stat().st_mtime, reverse=True)
        return next((p for p in candidates if _has_files(p, spec.required)), None)

    def find(self, spec: ModelSpec) -> Optional[Installed]:
        for folder in self.bundled_dirs:
            if _has_files(folder / spec.id, spec.required):
                return Installed(spec, folder / spec.id, "bundled")
        target = self._download_dir(spec)
        if (target / MARKER).is_file() and _has_files(target, spec.required):
            return Installed(spec, target, "downloaded")
        if self.use_hf_cache:
            snapshot = self._cached_snapshot(spec)
            if snapshot is not None:
                return Installed(spec, snapshot, "cache")
        return None

    def require(self, spec: ModelSpec) -> Path:
        found = self.find(spec)
        if found is None:
            raise ModelNotInstalled(spec)
        return found.path

    def installed(self, kind: Optional[str] = None) -> List[Installed]:
        found = (self.find(spec) for spec in catalog.all_models(kind))
        return [item for item in found if item is not None]

    def size_on_disk(self, spec: ModelSpec) -> int:
        found = self.find(spec)
        return _folder_size(found.path) if found else 0

    # -- changes --------------------------------------------------------------

    def remove(self, spec: ModelSpec) -> None:
        """Delete a downloaded model. Bundled and cached copies are left alone."""
        target = self._download_dir(spec)
        if target.is_dir():
            shutil.rmtree(target)

    def download(
        self,
        spec: ModelSpec,
        *,
        token: Optional[str] = None,
        progress: Optional[Callable[[int, int], None]] = None,
        cancel: Optional[threading.Event] = None,
    ) -> Path:
        """Download a model into the user's models folder and return its path.

        ``progress`` receives (bytes done, bytes total). Setting ``cancel``
        stops the worker process; a later call resumes the partial download.
        """
        target = self._download_dir(spec)
        target.mkdir(parents=True, exist_ok=True)
        (target / MARKER).unlink(missing_ok=True)

        env = privacy.online_environment()
        if token:
            env["HF_TOKEN"] = token
        else:
            env.pop("HF_TOKEN", None)
            env.pop("HUGGING_FACE_HUB_TOKEN", None)

        def on_event(event: Dict[str, Any]) -> None:
            if event.get("event") == "progress" and progress is not None:
                progress(int(event.get("done", 0)), int(event.get("total", 0)))

        error = run_worker(worker_command(spec.id, target), env, on_event, cancel)
        if cancel is not None and cancel.is_set():
            raise DownloadCancelled(f"The download of {spec.name} was cancelled.")
        if error:
            raise DownloadError(_friendly_download_error(spec, error))
        if not _has_files(target, spec.required):
            raise DownloadError(
                f"The download of {spec.name} finished but files are missing. Try again."
            )
        (target / MARKER).write_text(
            json.dumps({"id": spec.id, "repo": spec.repo}), encoding="utf-8"
        )
        return target


def run_worker(
    command: List[str],
    env: Mapping[str, str],
    on_event: Callable[[Dict[str, Any]], None],
    cancel: Optional[threading.Event] = None,
) -> Optional[str]:
    """Run a worker process to its end and pass on the events it prints.

    A worker prints one JSON object per line. Setting ``cancel`` stops the
    process. Returns what went wrong, or None when the worker succeeded.
    """
    process = subprocess.Popen(
        command,
        env=dict(env),
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        errors="replace",
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )
    stderr_tail: List[str] = []

    def drain_stderr() -> None:
        assert process.stderr is not None
        for line in process.stderr:
            stderr_tail.append(line.rstrip())
            del stderr_tail[:-20]

    threading.Thread(target=drain_stderr, daemon=True).start()

    if cancel is not None:

        def watch() -> None:
            while process.poll() is None:
                if cancel.wait(0.2):
                    process.terminate()
                    return

        threading.Thread(target=watch, daemon=True).start()

    error: Optional[str] = None
    assert process.stdout is not None
    for line in process.stdout:
        try:
            event = json.loads(line)
        except ValueError:
            continue
        if not isinstance(event, dict):
            continue
        if event.get("event") == "error":
            error = str(event.get("message", "unknown error"))
        else:
            on_event(event)
    code = process.wait()
    if code != 0 and not error:
        error = stderr_tail[-1] if stderr_tail else f"exit code {code}"
    return error


def worker_command(model_id: str, target: Path) -> List[str]:
    """Command line that runs the download worker in a new process."""
    if getattr(sys, "frozen", False):
        # Inside the packaged app there is no separate Python to call: the app's
        # own executable runs the worker when it sees this flag.
        return [sys.executable, "--download-worker", model_id, str(target)]
    return [sys.executable, "-m", "speech_pipeline.download", model_id, str(target)]


def matches(filename: str, patterns: Iterable[str]) -> bool:
    patterns = tuple(patterns)
    return not patterns or any(fnmatch.fnmatch(filename, p) for p in patterns)


def store_summary(store: ModelStore) -> List[Dict[str, object]]:
    """Every catalogue model with its install state, for the app and the CLI."""
    rows = []
    for spec in catalog.all_models():
        found = store.find(spec)
        row = spec.public()
        row.update(
            installed=found is not None,
            source=found.source if found else None,
            removable=found.removable if found else False,
            path=str(found.path) if found else None,
        )
        rows.append(row)
    return rows
