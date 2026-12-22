"""Keep the computer working while a job or a download runs.

Without this, an unattended computer goes to sleep in the middle of a long
recording, and macOS slows down ("App Nap") an app whose window is covered.
The hold lasts exactly as long as the work, never for the whole session. The
screen may still turn off, and closing a laptop's lid still puts it to sleep.
"""

from __future__ import annotations

import logging
import os
import shutil
import subprocess
import sys
from contextlib import contextmanager
from typing import Any, Callable, Iterator

logger = logging.getLogger(__name__)


def _hold_macos(reason: str) -> Callable[[], None]:
    from Foundation import NSActivityUserInitiated, NSProcessInfo

    # "User initiated" work prevents both idle sleep and App Nap.
    process = NSProcessInfo.processInfo()
    activity = process.beginActivityWithOptions_reason_(NSActivityUserInitiated, reason)
    return lambda: process.endActivity_(activity)


def _hold_windows(reason: str) -> Callable[[], None]:
    import ctypes

    continuous, system_required = 0x80000000, 0x00000001
    # The request belongs to the calling thread, which also has to withdraw it.
    set_state: Any = ctypes.windll.kernel32.SetThreadExecutionState  # type: ignore[attr-defined]
    set_state(ctypes.c_uint(continuous | system_required))
    return lambda: set_state(ctypes.c_uint(continuous))


def _hold_linux(reason: str) -> Callable[[], None]:
    if not shutil.which("systemd-inhibit"):
        raise RuntimeError("systemd-inhibit is not available")
    # The helper watches this process, so it cannot outlive a crash.
    process = subprocess.Popen(
        [
            "systemd-inhibit",
            "--what=idle:sleep",
            "--who=Speech Speaker Recognition",
            f"--why={reason}",
            "tail",
            f"--pid={os.getpid()}",
            "-f",
            "/dev/null",
        ],
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    return process.terminate


@contextmanager
def keep_awake(reason: str) -> Iterator[None]:
    """Hold the computer awake for the ``with`` block. Never fails the work."""
    hold = {"darwin": _hold_macos, "win32": _hold_windows}.get(sys.platform, _hold_linux)
    release = None
    try:
        release = hold(reason)
    except Exception as exc:
        logger.info("The computer may go to sleep during this work: %s", exc)
    try:
        yield
    finally:
        if release is not None:
            try:
                release()
            except Exception as exc:
                logger.warning("Could not release the sleep lock: %s", exc)
