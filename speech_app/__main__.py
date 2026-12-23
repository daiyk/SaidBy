"""Start the app: a local server plus a native window showing its interface.

    speech-app                 the desktop window
    speech-app --browser       the same interface in the default web browser
    speech-app --server        server only (development)

The packaged app also runs its helper processes (model downloads, the NVIDIA
add-on and the work on Intel graphics) through this entry point, because inside
the package there is no separate Python to launch.
"""

from __future__ import annotations

import argparse
import logging
import os
import subprocess
import sys
import threading
import time
import webbrowser
from typing import Any, List, Optional

# Importing the package first switches off tracking and network use, before
# any other library is loaded.
import speech_pipeline  # noqa: F401

from . import APP_ID, APP_NAME, paths, updates


def _setup_logging(verbose: bool) -> None:
    # A packaged app started from its icon has no terminal to write to.
    handlers: List[logging.Handler] = [logging.StreamHandler()] if sys.stderr else []
    try:
        handlers.append(logging.FileHandler(paths.log_file(), encoding="utf-8"))
    except OSError:
        pass
    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        handlers=handlers,
        force=True,
    )


def _tell_installer() -> None:
    """Let the Windows installer notice that the app is running (AppMutex)."""
    if sys.platform == "win32" and getattr(sys, "frozen", False):
        import ctypes

        # Never closed: Windows does that when the app ends.
        ctypes.windll.kernel32.CreateMutexW(None, False, "SpeechSpeakerRecognition")


def _window_icon() -> Optional[str]:
    """The icon for the window and its taskbar button, where the app has to name it."""
    if sys.platform != "win32":
        return None  # macOS takes it from the app, Linux from the desktop
    if not getattr(sys, "frozen", False):
        import ctypes

        # From the source the program is Python. Under a name of its own, the
        # taskbar shows the icon of the window and not the one of Python.
        ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID(f"{APP_ID}.Source")
    icon = paths.web_dir() / "icon.ico"
    return str(icon) if icon.is_file() else None


class _WindowDialogs:
    """The operating system's file dialogs, through the app window."""

    def __init__(self, extensions: List[str]):
        self.window: Any = None
        patterns = ";".join(f"*{ext}" for ext in sorted(extensions))
        self._file_types = (f"Audio and video ({patterns})", "All files (*.*)")

    def _ask(self, kind: str, **options: Any) -> List[str]:
        import webview

        dialog = {
            "open": webview.FileDialog.OPEN,
            "folder": webview.FileDialog.FOLDER,
            "save": webview.FileDialog.SAVE,
        }[kind]
        chosen = self.window.create_file_dialog(dialog, **options)
        if not chosen:
            return []
        return [chosen] if isinstance(chosen, str) else [str(item) for item in chosen]

    def open_files(self) -> List[str]:
        return self._ask("open", allow_multiple=True, file_types=self._file_types)

    def choose_folder(self) -> Optional[str]:
        chosen = self._ask("folder")
        return chosen[0] if chosen else None

    def save_file(self, suggested_name: str) -> Optional[str]:
        chosen = self._ask("save", save_filename=suggested_name)
        return chosen[0] if chosen else None


def _run_window(core: Any, server: Any, dialogs: _WindowDialogs, debug: bool) -> bool:
    """Show the native window. Returns False when no window system is usable."""
    try:
        import webview
        from webview.dom import DOMEventHandler
    except Exception as exc:
        logging.getLogger(__name__).warning("No native window available: %s", exc)
        return False

    window = webview.create_window(
        APP_NAME,
        server.start_url,
        width=1180,
        height=800,
        min_size=(900, 600),
        text_select=True,
    )
    if window is None:
        return False
    dialogs.window = window

    def on_drop(event: dict) -> None:
        # Only the native side knows where dropped files live on disk.
        files = (event.get("dataTransfer") or {}).get("files") or []
        dropped = [f["pywebviewFullPath"] for f in files if f.get("pywebviewFullPath")]
        if dropped:
            core.stage_files(dropped)

    def on_loaded() -> None:
        try:
            window.dom.document.on("drop", DOMEventHandler(on_drop, True, True))
        except Exception as exc:
            logging.getLogger(__name__).warning("Drag and drop is unavailable: %s", exc)

    window.events.loaded += on_loaded
    try:
        webview.start(debug=debug, icon=_window_icon())
    except Exception as exc:
        logging.getLogger(__name__).warning("The native window failed: %s", exc)
        return False
    return True


def main(argv: Optional[List[str]] = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    if args[:1] == ["--download-worker"]:
        from speech_pipeline.download import main as download_main

        return download_main(args[1:])
    if args[:1] == ["--nvidia-install"]:
        from .nvidia_install import main as install_main

        return install_main(args[1:])
    if args[:1] == ["--nvidia-check"]:
        from .nvidia import check_main

        return check_main(args[1:])
    if args[:1] == ["--intel-helper"]:
        from speech_pipeline.intel_helper import main as intel_main

        return intel_main()

    parser = argparse.ArgumentParser(prog="speech-app", description=APP_NAME)
    parser.add_argument("--browser", action="store_true", help="use the web browser, not a window")
    parser.add_argument("--server", action="store_true", help="run the server only")
    parser.add_argument("--port", type=int, default=0, help="port to listen on (default: any free)")
    parser.add_argument("--no-session", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--debug", action="store_true", help="verbose logs and web inspector")
    options = parser.parse_args(args)
    _setup_logging(options.debug)
    _tell_installer()
    log = logging.getLogger(__name__)

    from speech_pipeline.audio import MEDIA_EXTENSIONS

    from .core import AppCore
    from .server import Server

    native = not (options.browser or options.server)
    dialogs = _WindowDialogs(list(MEDIA_EXTENSIONS)) if native else None
    core = AppCore(dialogs=dialogs)
    # --no-session exists for automated tests of the interface; it lets any
    # local program use the API, so it is never the default.
    server = Server(core, port=options.port, require_session=not options.no_session)
    log.info("%s is listening on http://127.0.0.1:%d", APP_NAME, server.port)

    if options.server:
        log.info("Open %s", server.start_url)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
        return 0

    server.start()
    if native and dialogs is not None:
        restart = threading.Event()
        install = threading.Event()

        def close_and_restart() -> None:
            restart.set()
            dialogs.window.destroy()

        def close_and_install() -> None:
            core.wait_for_update()
            install.set()
            dialogs.window.destroy()

        core.updater = updates.create(core.busy, close_and_install)
        core.restarter = close_and_restart
        ran = _run_window(core, server, dialogs, options.debug)
        if isinstance(core.updater, updates.WinSparkleUpdater):
            core.updater.finish(ran and install.is_set())
        if ran:
            if restart.is_set() and not install.is_set():
                frozen = getattr(sys, "frozen", False)
                program = [sys.executable] if frozen else [sys.executable, "-m", "speech_app"]
                subprocess.Popen([*program, *args])
            if sys.platform == "win32":
                # Taking the window's .NET runtime apart takes up to 15 seconds.
                # Until then the app would count as running, for the installer too.
                logging.shutdown()
                os._exit(0)
            return 0

    # No window system (or --browser): fall back to the default web browser.
    core.dialogs = None
    core.updater = None
    core.restarter = None
    webbrowser.open(server.start_url)
    log.info("The app is open in your web browser. Close this program to quit.")
    try:
        while threading.main_thread().is_alive():
            time.sleep(3600)
    except KeyboardInterrupt:
        pass
    return 0


if __name__ == "__main__":
    sys.exit(main())
