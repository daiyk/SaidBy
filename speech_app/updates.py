"""In-app updates, checked only when the user asks for it.

The packaged macOS app carries the Sparkle framework, which shows its own
windows, downloads the new version, verifies its signature and swaps the app.
Where to look and which key to trust is in the app's ``Info.plist``, written by
``packaging/build_macos.sh``. Automatic checks are switched off there, and
Sparkle is not even loaded before the first request, so the app stays offline
until someone presses the button.

Everywhere else (Windows, Linux, running from the source, a build without an
update key) there is no updater and the button opens the releases page.
"""

from __future__ import annotations

import logging
import sys
import threading
import time
from functools import lru_cache
from pathlib import Path
from typing import Any, Callable, Optional

logger = logging.getLogger(__name__)

RELEASES_URL = "https://github.com/daiyk/Speech-Speaker-Recognition/releases"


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


def create(busy: Callable[[], bool]) -> Optional[SparkleUpdater]:
    """The updater of this build, or None when it has none."""
    try:
        framework = _sparkle_path()
    except Exception as exc:
        logger.warning("In-app updates are unavailable: %s", exc)
        return None
    return SparkleUpdater(framework, busy) if framework else None
