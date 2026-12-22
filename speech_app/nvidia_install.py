"""Worker that downloads and unpacks the NVIDIA add-on (see ``speech_app.nvidia``).

The app runs itself with ``--nvidia-install <folder>`` for this, only after the
user asked for the add-on. Stopping the process cancels the installation: the
download is kept and resumed the next time, everything else is started over.
One JSON object per line goes to standard output:

    {"event": "progress", "stage": "download", "done": <bytes>, "total": <bytes>}
    {"event": "error", "message": "..."}

The stages are ``download``, ``verify``, ``unpack`` and ``test``. The add-on
gets its final name only after all of them, so an unfinished one is never used.
"""

from __future__ import annotations

import errno
import hashlib
import json
import logging
import re
import shutil
import sys
import time
import zipfile
from http.client import HTTPException
from pathlib import Path, PurePosixPath
from typing import Any, Callable, List
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from . import nvidia, paths
from .nvidia import MARKER, PARTIAL, UNPACKING, AddonInfo

logger = logging.getLogger(__name__)

Report = Callable[[str, int, int], None]

BLOCK = 1 << 20
# Space that has to stay free, so that the computer keeps working.
RESERVE = 500_000_000
# Pauses between attempts when the connection is lost without any progress.
RETRY_SECONDS = (1, 2, 5, 10, 20)

# Parts of the package that are only needed to build software with it.
_NOT_NEEDED = ("torch/include/", "torch/share/cmake/")


class InstallError(RuntimeError):
    """A problem to show to the user as is."""


def wanted(name: str) -> bool:
    """Whether the app needs this file of the package."""
    return not (name.endswith(("/", ".lib")) or name.startswith(_NOT_NEEDED))


def _gigabytes(size: int) -> str:
    return f"{size / 1e9:.1f} GB"


def check_space(info: AddonInfo, root: Path, have: int) -> None:
    needed = info.size - have + info.unpacked_size + RESERVE
    free = shutil.disk_usage(root).free
    if free < needed:
        raise InstallError(
            f"Not enough disk space: the installation needs {_gigabytes(needed)}, and "
            f"{_gigabytes(free)} are free. Later the add-on takes {_gigabytes(info.unpacked_size)}."
        )


def _fetch(info: AddonInfo, target: Path, report: Report) -> None:
    """One request for whatever is still missing."""
    have = target.stat().st_size if target.is_file() else 0
    request = Request(info.url, headers={"Range": f"bytes={have}-"} if have else {})
    with urlopen(request, timeout=30) as response:
        if have and response.status != 206:
            have = 0  # the server sends the whole file again
        total = have + int(response.headers.get("Content-Length") or 0)
        if total != info.size:
            raise InstallError("PyTorch's server offers a different file. Update the app.")
        with open(target, "ab" if have else "wb") as out:
            while block := response.read(BLOCK):
                out.write(block)
                have += len(block)
                report("download", have, info.size)


def download(info: AddonInfo, target: Path, report: Report) -> None:
    """Fetch the package, continuing an earlier download if there is one."""
    failures = 0
    while True:
        have = target.stat().st_size if target.is_file() else 0
        if have > info.size:
            target.unlink()
            continue
        report("download", have, info.size)
        if have == info.size:
            return
        try:
            _fetch(info, target, report)
        except HTTPError as exc:
            if exc.code < 500:
                raise InstallError(f"PyTorch's server refused the download ({exc.code}).") from exc
            reason: Exception = exc
        except OSError as exc:  # also what urllib raises when there is no connection
            if exc.errno == errno.ENOSPC:
                raise
            reason = exc
        except HTTPException as exc:
            reason = exc
        else:
            if target.stat().st_size == info.size:
                return
            reason = ConnectionError("the connection was closed early")
        if target.is_file() and target.stat().st_size > have:
            failures = 0
        elif failures == len(RETRY_SECONDS):
            raise InstallError(
                "Could not reach PyTorch's server. Check the internet connection and try "
                "again; the download continues where it stopped."
            ) from reason
        logger.warning("The download was interrupted: %s", reason)
        time.sleep(RETRY_SECONDS[failures])
        failures += 1


def verify(info: AddonInfo, file: Path, report: Report) -> None:
    digest, done = hashlib.sha256(), 0
    with open(file, "rb") as content:
        while block := content.read(8 * BLOCK):
            digest.update(block)
            done += len(block)
            report("verify", done, info.size)
    if digest.hexdigest() != info.sha256:
        file.unlink()
        raise InstallError("The downloaded file is damaged and was deleted. Try again.")


def unpack(file: Path, target: Path, report: Report) -> None:
    root = nvidia.long_path(target)
    with zipfile.ZipFile(file) as package:
        members = [m for m in package.infolist() if wanted(m.filename)]
        total, done = sum(m.file_size for m in members), 0
        for member in members:
            name = PurePosixPath(member.filename)
            if name.is_absolute() or ".." in name.parts or re.search(r"[\\:]", member.filename):
                raise InstallError("The package contains an unexpected file name.")
            destination = root.joinpath(*name.parts)
            destination.parent.mkdir(parents=True, exist_ok=True)
            with package.open(member) as source, open(destination, "wb") as out:
                while block := source.read(4 * BLOCK):
                    out.write(block)
                    done += len(block)
                    report("unpack", done, total)


def install(
    info: AddonInfo,
    root: Path,
    report: Report,
    check: Callable[[Path], str] = nvidia.check,
) -> None:
    root.mkdir(parents=True, exist_ok=True)
    final = root / info.folder_name
    partial = root / (info.folder_name + PARTIAL)
    unpacking = root / (info.folder_name + UNPACKING)
    with nvidia.exclusive(root) as alone:
        if not alone:
            raise InstallError("Another copy of the app is installing the add-on.")
        nvidia.delete(unpacking)
        check_space(info, root, partial.stat().st_size if partial.is_file() else 0)
        download(info, partial, report)
        verify(info, partial, report)
        try:
            unpack(partial, unpacking, report)
            report("test", 0, 0)
            problem = check(unpacking)
            if problem:
                raise InstallError(
                    f"The add-on does not work on this computer: {problem.rstrip('. ')}."
                )
            marker = {"version": info.version, "sha256": info.sha256}
            (unpacking / MARKER).write_text(json.dumps(marker), encoding="utf-8")
            nvidia.delete(final)
            nvidia.patiently(lambda: unpacking.rename(final))
        except BaseException:
            nvidia.delete(unpacking)
            raise
        # The download has done its work, and older versions are of no use now.
        for item in root.iterdir():
            if item.name not in (final.name, nvidia.LOCK):
                try:
                    nvidia.delete(item)
                except OSError as exc:
                    logger.warning("Could not delete %s: %s", item, exc)


def main(arguments: List[str]) -> int:
    def emit(**event: Any) -> None:
        try:
            sys.stdout.write(json.dumps(event) + "\n")
            sys.stdout.flush()
        except (OSError, AttributeError):
            sys.exit(1)  # the app is gone, so nobody wants the add-on now

    last = (0.0, "")

    def report(stage: str, done: int, total: int) -> None:
        nonlocal last
        now = time.monotonic()
        if stage != last[1] or done == total or now - last[0] > 0.3:
            last = (now, stage)
            emit(event="progress", stage=stage, done=done, total=total)

    try:
        info = nvidia.load_info(paths.nvidia_info_file())
        if info is None:
            raise InstallError("This version of the app has no NVIDIA add-on.")
        install(info, Path(arguments[0]), report)
        return 0
    except InstallError as exc:
        message = str(exc)
    except OSError as exc:
        full = exc.errno == errno.ENOSPC
        message = "The disk is full." if full else f"The installation failed: {exc}"
    except Exception as exc:
        message = f"The installation failed: {type(exc).__name__}: {exc}"
    emit(event="error", message=message)
    return 1
