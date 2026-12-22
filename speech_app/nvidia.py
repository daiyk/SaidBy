"""The NVIDIA add-on: faster transcription on Windows PCs with a suitable card.

The Windows app contains the processor-only PyTorch. The add-on is PyTorch's own
NVIDIA package, which also brings the CUDA libraries that Whisper's engine needs.
It is downloaded only when the user asks for it (``speech_app.nvidia_install``)
and unpacked into the app's data folder, so it survives app updates.

Which of the two a run uses is decided once, at the start and before anything
imports torch: the add-on's folder goes first on Python's import path, and
everything else comes from the app as usual. A separate process tries the add-on
first. If it does not work there, the app keeps the built-in PyTorch and says
why; torch cannot be swapped any more once its libraries are loaded.

Which package fits this app is written into ``nvidia_addon.json`` when the app
is built (``packaging/nvidia_addon.py``). Without that file, as on macOS and
Linux, there is no add-on.
"""

from __future__ import annotations

import ctypes
import importlib
import json
import logging
import os
import shutil
import subprocess
import sys
import threading
import time
from contextlib import contextmanager
from dataclasses import dataclass, fields
from importlib import metadata
from pathlib import Path
from typing import Any, Callable, Dict, Iterator, List, Optional, Tuple

from speech_pipeline.store import run_worker

from .keep_awake import keep_awake

logger = logging.getLogger(__name__)

MARKER = ".installed.json"
UNPACKING = ".unpacking"  # a folder that is not complete yet
PARTIAL = ".part"  # a download that can be resumed
LOCK = ".lock"

# Whisper large-v3 turbo with pyannote was measured to take 4.2 GB of the card,
# so a card with 4 GB is too small and one with 6 GB leaves room for the desktop.
MIN_MEMORY = 5_500_000_000
# Reading 4 GB of libraries for the first time takes a while on a slow disk.
CHECK_SECONDS = 180

NONE, INSTALLING, READY, ACTIVE, FAILED, REMOVING = (
    "none",  # not installed
    "installing",
    "ready",  # installed, used from the next start on
    "active",  # this run uses it
    "failed",  # installed, but this run uses the built-in PyTorch
    "removing",  # deleted at the next start
)


# -- what the add-on is ---------------------------------------------------------


@dataclass(frozen=True)
class AddonInfo:
    """The PyTorch package that belongs to this version of the app."""

    version: str  # "2.14.1+cu126"
    python: str  # "cp313"
    url: str
    sha256: str
    size: int  # of the download, in bytes
    unpacked_size: int
    min_cuda: int  # as the driver reports it: 12000 is CUDA 12.0
    min_driver: str  # the same as a driver version, for people
    generations: Tuple[int, ...]  # card generations this build has code for

    @property
    def folder_name(self) -> str:
        return f"torch-{self.version}-{self.python}"


def load_info(file: Path) -> Optional[AddonInfo]:
    """The add-on for this app, or None when there is none that fits."""
    try:
        raw = json.loads(file.read_text(encoding="utf-8"))
        raw["generations"] = tuple(raw["generations"])
        info = AddonInfo(**{f.name: raw[f.name] for f in fields(AddonInfo)})
        built_in = metadata.version("torch")
    except FileNotFoundError:
        return None
    except (OSError, ValueError, KeyError, TypeError, metadata.PackageNotFoundError) as exc:
        logger.warning("The NVIDIA add-on is not available: %s", exc)
        return None
    if "+cu" in built_in:
        return None  # running from the source with the NVIDIA build installed
    python = f"cp{sys.version_info.major}{sys.version_info.minor}"
    if info.version.split("+")[0] != built_in.split("+")[0] or info.python != python:
        logger.warning("The NVIDIA add-on %s does not fit this app", info.folder_name)
        return None
    return info


# -- the card --------------------------------------------------------------------


@dataclass(frozen=True)
class Card:
    name: str
    generation: int  # first digit of NVIDIA's "compute capability": 8 is RTX 30 and 40
    memory: int
    cuda: int  # newest CUDA version the driver can run: 13010 is 13.1


def _driver_library() -> Any:
    # Part of the NVIDIA driver. Only ever taken from the Windows system folder.
    return ctypes.WinDLL("nvcuda.dll", winmode=0x800)  # type: ignore[attr-defined]


def detect_card(library: Callable[[], Any] = _driver_library) -> Optional[Card]:
    """The NVIDIA card PyTorch would use, asked from the driver itself.

    Works offline and without torch, and takes a few milliseconds.
    """
    try:
        driver = library()
    except (OSError, AttributeError):
        return None  # no NVIDIA driver on this computer

    def number(function: str, *arguments: Any, kind: Any = ctypes.c_int) -> int:
        value = kind()
        code = getattr(driver, function)(ctypes.byref(value), *arguments)
        if code:
            raise OSError(f"{function} answered with error {code}")
        return int(value.value)

    try:
        cuda = number("cuDriverGetVersion")
        if driver.cuInit(0) or not number("cuDeviceGetCount"):
            return None  # a driver without a usable card
        device = number("cuDeviceGet", 0)
        name = ctypes.create_string_buffer(256)
        if driver.cuDeviceGetName(name, len(name), device):
            return None
        return Card(
            name=name.value.decode("utf-8", "replace"),
            generation=number("cuDeviceGetAttribute", 75, device),
            memory=number("cuDeviceTotalMem_v2", device, kind=ctypes.c_size_t),
            cuda=cuda,
        )
    except (OSError, AttributeError) as exc:
        logger.warning("Could not ask the NVIDIA driver about the card: %s", exc)
        return None


def problem_with(card: Card, info: AddonInfo) -> str:
    """Why the add-on cannot work with this card, or "" when it can."""
    if card.generation > max(info.generations):
        return f"The {card.name} is newer than this version of the app supports."
    if card.generation not in info.generations:
        return f"The {card.name} is too old for the add-on."
    if card.memory < MIN_MEMORY:
        return f"The {card.name} has less than 6 GB of memory, which is too little."
    if card.cuda < info.min_cuda:
        return (
            f"The driver of the {card.name} is too old. Update it to version "
            f"{info.min_driver} or newer from NVIDIA's website, then restart the app."
        )
    return ""


# -- files ------------------------------------------------------------------------


def long_path(path: Path) -> Path:
    """The same path, without the 260 characters Windows allows by default."""
    text = os.path.abspath(path)
    if sys.platform != "win32" or text.startswith("\\\\"):
        return Path(text)
    return Path("\\\\?\\" + text)


def patiently(action: Callable[[], Any], seconds: float = 15.0) -> Any:
    """Virus scanners and closing programs hold on to files for a moment."""
    deadline = time.monotonic() + seconds
    while True:
        try:
            return action()
        except PermissionError:
            if time.monotonic() > deadline:
                raise
            time.sleep(0.25)


def delete(path: Path, seconds: float = 15.0) -> None:
    def attempt() -> None:
        if path.is_dir():
            shutil.rmtree(long_path(path))
        else:
            path.unlink(missing_ok=True)

    patiently(attempt, seconds)


@contextmanager
def exclusive(root: Path) -> Iterator[bool]:
    """Yields False when another running copy of the app is changing the add-on."""
    root.mkdir(parents=True, exist_ok=True)
    with open(root / LOCK, "a+b") as file:
        alone = True
        if sys.platform == "win32":
            import msvcrt

            try:
                # Released when the file is closed, or when the process ends.
                file.seek(0)
                msvcrt.locking(file.fileno(), msvcrt.LK_NBLCK, 1)
            except OSError:
                alone = False
        yield alone


def is_installed(folder: Path) -> bool:
    return (folder / MARKER).is_file()


def _size(path: Path) -> int:
    if path.is_file():
        return path.stat().st_size
    return sum(p.stat().st_size for p in long_path(path).rglob("*") if p.is_file())


def tidy(root: Path, info: AddonInfo) -> None:
    """Delete what a removal or an interrupted installation left behind.

    A download that can still be resumed stays, and so does the finished add-on
    of another app version: only a removal or a new installation deletes that.
    """
    if not root.is_dir():
        return
    with exclusive(root) as alone:
        if not alone:
            return
        for item in root.iterdir():
            if item.name in (LOCK, info.folder_name + PARTIAL) or is_installed(item):
                continue
            try:
                delete(item)
            except OSError as exc:
                logger.warning("Could not delete %s: %s", item, exc)


# -- trying it out -----------------------------------------------------------------


def _self_command(*arguments: str) -> List[str]:
    """Run this app again as a helper, packaged or from the source."""
    if getattr(sys, "frozen", False):
        return [sys.executable, *arguments]
    return [sys.executable, "-m", "speech_app", *arguments]


def check(folder: Path) -> str:
    """Try the add-on in a process of its own. Returns "" or what went wrong.

    Loading native libraries that do not fit can end a process without an
    error, so the app itself never takes that risk.
    """
    try:
        done = subprocess.run(
            _self_command("--nvidia-check", str(folder)),
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=CHECK_SECONDS,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
    except subprocess.TimeoutExpired:
        return "it did not start in time"
    except OSError as exc:
        return str(exc)
    for line in reversed(done.stdout.splitlines()):
        try:
            answer = json.loads(line)
        except ValueError:
            continue
        if isinstance(answer, dict) and "problem" in answer:
            return str(answer["problem"])
    logger.warning("The NVIDIA add-on stopped the check: %s", done.stderr[-2000:])
    return f"it stopped unexpectedly (code {done.returncode & 0xFFFFFFFF:#x})"


def check_main(arguments: List[str]) -> int:
    """What the helper process does: load everything and calculate on the card."""
    problem = ""
    try:
        folder = Path(arguments[0])
        activate(folder)
        # Lets this first import keep its compiled files, so later starts are faster.
        sys.dont_write_bytecode = False
        import torch

        if folder.resolve() not in Path(torch.__file__).resolve().parents:
            raise RuntimeError("the app loaded its built-in PyTorch instead")
        square = torch.ones(64, 64, device="cuda")
        if float((square @ square).sum()) != 64.0**3:
            raise RuntimeError("the card calculates wrongly")
        torch.nn.functional.conv1d(square[None], torch.ones(8, 64, 3, device="cuda"))
        import torchaudio  # noqa: F401  # the app's own, which has to fit

        import ctranslate2

        if not ctranslate2.get_cuda_device_count():
            raise RuntimeError("Whisper's engine does not find the card")
    except BaseException as exc:
        problem = (str(exc).strip().splitlines() or [""])[0] or type(exc).__name__
    if sys.stdout is not None:
        print(json.dumps({"problem": problem}), flush=True)
    return 1 if problem else 0


def activate(folder: Path) -> None:
    """Make this process use the add-on. Only works before torch is imported."""
    if "torch" in sys.modules:
        raise RuntimeError("PyTorch is already loaded")
    sys.path.insert(0, str(folder))
    importlib.invalidate_caches()


# -- the add-on as the app sees it ---------------------------------------------------


class Addon:
    """Installs, removes and activates the add-on, and describes its state."""

    def __init__(self, root: Path, info: Optional[AddonInfo], notify: Callable[[], None]):
        self.root = root
        self.info = info
        self._notify = notify
        self._lock = threading.RLock()
        self._cancel = threading.Event()
        self._card: Optional[Card] = None
        self._state = NONE
        self._problem = ""  # why the card or the installed add-on cannot be used
        self._error = ""  # why the last installation failed
        self._stage, self._done, self._total = "", 0, 0
        self._leftover = 0

    @property
    def folder(self) -> Path:
        assert self.info is not None
        return self.root / self.info.folder_name

    @property
    def installing(self) -> bool:
        return self._state == INSTALLING

    def prepare(self) -> None:
        """Decide which PyTorch this run uses. Nothing may import torch before."""
        if self.info is None:
            return
        self._card = detect_card()
        self._problem = problem_with(self._card, self.info) if self._card else ""
        tidy(self.root, self.info)
        self._measure()
        if not is_installed(self.folder):
            return
        problem = self._problem
        if self._card is None:
            problem = "No NVIDIA graphics card was found."
        if not problem:
            reason = check(self.folder)
            if reason:
                problem = f"The NVIDIA add-on could not be used: {reason.rstrip('. ')}."
        if not problem:
            activate(self.folder)
        with self._lock:
            self._state, self._problem = (FAILED, problem) if problem else (ACTIVE, "")
        logger.info("NVIDIA add-on: %s", problem or f"in use on {self._card}")

    def public(self, dismissed: bool) -> Optional[Dict[str, Any]]:
        """For the interface; None when there is nothing to say on this computer."""
        with self._lock:
            if self.info is None or (
                self._card is None and self._state == NONE and not self._leftover
            ):
                return None
            free_choice = self._state == NONE and self._card is not None and not self._problem
            return {
                "card": self._card.name if self._card else "",
                "state": self._state,
                "problem": self._problem,
                "error": self._error,
                "can_install": free_choice,
                "offer": free_choice and not dismissed,
                "stage": self._stage,
                "done": self._done,
                "total": self._total,
                "download_bytes": self.info.size,
                "disk_bytes": self.info.unpacked_size,
                "leftover_bytes": self._leftover,
            }

    def _measure(self) -> None:
        """How much space unfinished downloads and unused versions take."""
        leftover = 0
        if self.info is not None and self.root.is_dir():
            for item in self.root.iterdir():
                if item.name not in (LOCK, self.info.folder_name):
                    try:
                        leftover += _size(item)
                    except OSError:
                        pass
        self._leftover = leftover

    def install(self) -> bool:
        """Download and install in the background. False when that is not possible."""
        with self._lock:
            if self.info is None or self._card is None or self._problem or self._state != NONE:
                return False
            self._cancel = threading.Event()
            self._state, self._error = INSTALLING, ""
            self._stage, self._done, self._total = "download", 0, self.info.size
        threading.Thread(target=self._install, name="nvidia-add-on", daemon=True).start()
        self._notify()
        return True

    def _install(self) -> None:
        last = 0.0

        def on_event(event: Dict[str, Any]) -> None:
            nonlocal last
            if event.get("event") != "progress":
                return
            stage = str(event.get("stage", ""))
            changed = stage != self._stage
            self._stage = stage
            self._done, self._total = int(event.get("done", 0)), int(event.get("total", 0))
            now = time.monotonic()
            if changed or now - last > 0.3:
                last = now
                self._notify()

        try:
            with keep_awake("Installing the NVIDIA add-on"):
                error = run_worker(
                    _self_command("--nvidia-install", str(self.root)),
                    os.environ,
                    on_event,
                    self._cancel,
                )
        except Exception as exc:
            logger.exception("Installing the NVIDIA add-on failed")
            error = str(exc)
        if is_installed(self.folder):
            error = None  # finished, even if a cancel came at the last moment
        elif self._cancel.is_set():
            try:
                assert self.info is not None
                tidy(self.root, self.info)
            except OSError as exc:
                logger.warning("Could not tidy up: %s", exc)
        elif not error:
            error = "The installation did not finish. Try again."
        self._measure()
        with self._lock:
            done = is_installed(self.folder)
            self._state = READY if done else NONE
            self._error = "" if done or self._cancel.is_set() else str(error)
            self._stage = ""
        if self._error:
            logger.warning("The NVIDIA add-on was not installed: %s", self._error)
        self._notify()

    def cancel(self) -> None:
        with self._lock:
            if self._state == INSTALLING:
                # The last step takes seconds and has files open that a cancel deletes.
                if self._stage != "test":
                    self._cancel.set()
            else:
                self._error = ""  # dismisses the message
        self._notify()

    def remove(self) -> None:
        """Delete the add-on, or at the next start if this run is using it."""
        with self._lock:
            if self.info is None or self._state == INSTALLING:
                return
            in_use = self._state in (ACTIVE, REMOVING)
            (self.folder / MARKER).unlink(missing_ok=True)
            for item in list(self.root.iterdir()) if self.root.is_dir() else []:
                if item.name == LOCK or (in_use and item == self.folder):
                    continue
                delete(item, seconds=3.0)
            self._state = REMOVING if in_use else NONE
            self._error = ""
            if not in_use and self._card is not None and self.info is not None:
                self._problem = problem_with(self._card, self.info)
            self._measure()
        self._notify()
