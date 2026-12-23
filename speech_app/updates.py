"""In-app updates, only when requested in a packaged desktop window.

Sparkle on macOS and WinSparkle on Windows show the update, download it and
verify its signature. Neither library loads until the first check. Builds
without an update key link to the releases page.
"""

from __future__ import annotations

import json
import logging
import os
import re
import subprocess
import sys
import threading
import time
import webbrowser
from functools import lru_cache
from pathlib import Path
from typing import TYPE_CHECKING, Any, BinaryIO, Callable, Optional

from speech_pipeline import __version__

from . import APP_NAME, paths

if TYPE_CHECKING:
    from ._winsparkle import WinSparkle

logger = logging.getLogger(__name__)

RELEASES_URL = "https://github.com/daiyk/SaidBy/releases"


def _sparkle_path() -> Optional[Path]:
    """The Sparkle framework inside this app, if this build has one."""
    if sys.platform != "darwin" or not getattr(sys, "frozen", False):
        return None
    from Foundation import NSBundle

    bundle = NSBundle.mainBundle()
    framework = Path(str(bundle.privateFrameworksPath())) / "Sparkle.framework"
    configured = bundle.objectForInfoDictionaryKey_("SUFeedURL")
    return framework if configured and framework.is_dir() else None


@lru_cache(maxsize=None)  # Objective-C knows only one class of each name
def _delegate_class() -> Any:
    import objc
    from Foundation import NSObject
    from PyObjCTools import AppHelper

    # Python has to be told what the block it receives looks like to call it.
    objc.registerMetaDataForSelector(
        b"NSObject",
        b"updater:shouldPostponeRelaunchForUpdate:untilInvokingBlock:",
        {
            "retval": {"type": objc._C_NSBOOL},
            "arguments": {
                4: {
                    "type": b"@?",
                    "callable": {
                        "retval": {"type": b"v"},
                        "arguments": {0: {"type": b"^v"}},
                    },
                }
            },
        },
    )

    class SpeechAppUpdaterDelegate(NSObject):  # type: ignore[misc]
        busy: Callable[[], bool] = staticmethod(lambda: False)

        def updater_shouldPostponeRelaunchForUpdate_untilInvokingBlock_(
            self, updater: Any, item: Any, install: Callable[[], None]
        ) -> bool:
            """A transcription started after the check finishes before the restart."""
            busy = self.busy
            if not busy():
                return False
            logger.info("The update waits for the running work to finish.")

            def wait() -> None:
                while busy():
                    time.sleep(1.0)
                AppHelper.callAfter(install)

            threading.Thread(target=wait, name="update", daemon=True).start()
            return True

    return SpeechAppUpdaterDelegate


class SparkleUpdater:
    """Sparkle's standard windows. Needs the running main loop of the app window."""

    def __init__(self, framework: Path, busy: Callable[[], bool]):
        self._framework = framework
        self._busy = busy
        self._controller: Any = None
        self._delegate: Any = None  # Sparkle does not keep it alive itself

    def check(self) -> None:
        """Look for a new version and offer it. Returns at once."""
        from PyObjCTools import AppHelper

        AppHelper.callAfter(self._check)

    def _check(self) -> None:
        try:
            if self._controller is None:
                self._controller = self._start()
            self._controller.checkForUpdates_(None)
        except Exception:
            logger.exception("The check for updates failed")

    def _start(self) -> Any:
        import objc

        loaded: dict = {}
        objc.loadBundle("Sparkle", loaded, bundle_path=str(self._framework), scan_classes=False)
        self._delegate = _delegate_class().alloc().init()
        self._delegate.busy = self._busy
        controller = objc.lookUpClass("SPUStandardUpdaterController").alloc()
        return controller.initWithStartingUpdater_updaterDelegate_userDriverDelegate_(
            True, self._delegate, None
        )


def _download_dir(name: str) -> Path | None:
    """WinSparkle creates a fresh Update-<UUID> directly under GetTempPath()."""
    from ._winsparkle import temp_dir

    if not re.fullmatch(r"Update-[0-9a-f]{8}-(?:[0-9a-f]{4}-){3}[0-9a-f]{12}", name, re.I):
        return None
    folder = temp_dir() / name
    if folder.is_symlink() or folder.is_junction():
        return None
    return folder


def _remove_download(marker: Path) -> None:
    """Never recursively delete a path read from a user-writable text file."""
    try:
        folder = _download_dir(marker.read_text(encoding="utf-8"))
        if folder and folder.is_dir():
            for file in folder.iterdir():
                if file.suffix.lower() == ".exe" and file.is_file():
                    file.unlink()
            folder.rmdir()
        marker.unlink()
    except FileNotFoundError:
        pass
    except (OSError, ValueError) as exc:
        # On the first relaunch Setup may still be running. Try next time.
        logger.info("Could not remove the previous update yet: %s", exc)


class WinSparkleUpdater:
    """Take ownership of the verified download. Only run it after the window closes."""

    def __init__(self, dll: Path, feed: str, key: str, shutdown: Callable[[], None]):
        self._dll = dll
        self._feed = feed
        self._key = key
        self._shutdown = shutdown
        self._library: WinSparkle | None = None
        self._lock = threading.Lock()
        self._active = threading.Event()
        self._closed = False
        self._installer: BinaryIO | None = None
        self._marker = paths.data_dir() / "update-download.txt"
        _remove_download(self._marker)

    def check(self) -> None:
        """Keep repeated button presses from resetting an open download dialog."""
        from ._winsparkle import WinSparkle

        with self._lock:
            if self._closed or self._active.is_set():
                return
            self._active.set()
            try:
                if self._library is None:
                    library = WinSparkle(
                        self._dll, self._accept, self._request_shutdown, self._dismissed
                    )
                    library.start(APP_NAME, __version__, self._feed, self._key)
                    self._library = library
                self._library.dll.win_sparkle_check_update_with_ui()
            except Exception:
                logger.exception("In-app updates are unavailable")
                self._active.clear()
                webbrowser.open(RELEASES_URL)

    def _remember_download(self) -> None:
        if self._library is None:
            return
        folder = self._library.values.pop(b"UpdateTempDir", None)
        if folder:
            try:
                self._marker.write_text(Path(folder).name, encoding="utf-8")
            except OSError:
                logger.exception("Could not remember the update download folder")

    def _dismissed(self) -> None:
        # A user may close "Ready to install" and later download another copy.
        # Retire the first download before WinSparkle forgets its location.
        if self._installer is None:
            self._remember_download()
            _remove_download(self._marker)
            self._active.clear()

    def _accept(self, filename: str) -> int:
        # This runs on WinSparkle's UI thread. Never return 0, even on an
        # exception: that would run the installer with arguments from the feed.
        try:
            from ._winsparkle import file_version, lock_installer

            path = Path(filename)
            if (
                self._library is None
                or self._closed
                or self._installer is not None
                or self._library.values.get(b"UpdateTempDir") != str(path.parent)
                or path.parent != _download_dir(path.parent.name)
                or path.suffix.lower() != ".exe"
                or path.is_symlink()
            ):
                raise ValueError("Unexpected installer path")
            installer = lock_installer(path)
            try:
                # The feed's version isn't signed. The installer's version is.
                version = file_version(path)
                if version <= (*map(int, __version__.split(".")), 0):
                    raise ValueError(f"The installer {version} is not newer than {__version__}")
            except Exception:
                installer.close()
                raise
            self._installer = installer
            return 1
        except Exception:
            logger.exception("Refusing to install the update")
            return -1

    def _request_shutdown(self) -> None:
        if self._installer is not None and not self._closed:
            # WinSparkle must be free to finish closing its own window.
            threading.Thread(target=self._shutdown, name="update", daemon=True).start()

    def finish(self, install: bool) -> None:
        """Called on the main thread once the native window has closed."""
        with self._lock:
            if self._closed:
                return
            self._closed = True
            if self._library is None:
                return
            self._library.dll.win_sparkle_cleanup()
            self._remember_download()
            if self._installer is None:
                return
            with self._installer:
                if install:
                    self._launch()

    def _launch(self) -> None:
        import ctypes

        assert self._installer is not None
        # Give Setup a clean DLL search path and its child a fresh PyInstaller runtime.
        ctypes.windll.kernel32.SetDllDirectoryW(None)
        try:
            subprocess.Popen(
                [self._installer.name, "/SILENT", "/NOCANCEL", "/NORESTART", "/UPDATE=1"],
                env={**os.environ, "PYINSTALLER_RESET_ENVIRONMENT": "1"},
            )
        except OSError as exc:
            logger.exception("Could not start the installer")
            ctypes.windll.user32.MessageBoxW(
                None, f"Could not start the update.\n\n{exc}", APP_NAME, 16
            )


def create(
    busy: Callable[[], bool], shutdown: Callable[[], None] | None = None
) -> SparkleUpdater | WinSparkleUpdater | None:
    """The updater of this build, or None when it has none."""
    try:
        if sys.platform == "win32" and getattr(sys, "frozen", False) and shutdown:
            folder = paths.resource_dir()
            dll = folder / "WinSparkle" / "WinSparkle.dll"
            config = folder / "update.json"
            if not dll.is_file() or not config.is_file():
                return None
            settings = json.loads(config.read_text(encoding="utf-8"))
            feed, key = settings["feed"], settings["public_key"]
            if not (isinstance(feed, str) and feed and isinstance(key, str) and key):
                return None
            return WinSparkleUpdater(dll, feed, key, shutdown)
        framework = _sparkle_path()
    except Exception as exc:
        logger.warning("In-app updates are unavailable: %s", exc)
        return None
    return SparkleUpdater(framework, busy) if framework else None
