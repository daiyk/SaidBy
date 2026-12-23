"""Start a packaged app with disposable data and verify what the release will ship."""

from __future__ import annotations

import json
import os
import plistlib
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parent.parent
DIST = ROOT / "dist"


def windows_app(version: str, key: str) -> Path:
    from winsparkle import FEED

    sys.path.insert(0, str(ROOT))
    from speech_app._winsparkle import file_version

    installer = DIST / f"SaidBy-{version}-windows-setup.exe"
    if file_version(installer) != (*map(int, version.split(".")), 0):
        raise RuntimeError("The installer has the wrong file version.")
    folder = DIST / "SaidBy" / "_internal" / "speech_app"
    config = folder / "update.json"
    library = folder / "WinSparkle"
    if key:
        if json.loads(config.read_text(encoding="utf-8")) != {"feed": FEED, "public_key": key}:
            raise RuntimeError("Incorrect WinSparkle configuration.")
        for name in ("WinSparkle.dll", "COPYING", "COPYING.expat"):
            if not (library / name).is_file():
                raise RuntimeError(f"Missing WinSparkle file {name}.")
    elif config.exists() or library.exists():
        raise RuntimeError("An unkeyed build contains WinSparkle.")
    return DIST / "SaidBy" / "SaidBy.exe"


def mac_app(key: str) -> Path:
    folder = DIST / "SaidBy.app" / "Contents"
    if key:
        info = plistlib.loads((folder / "Info.plist").read_bytes())
        if (
            info.get("SUPublicEDKey") != key
            or not (folder / "Frameworks/Sparkle.framework").is_dir()
        ):
            raise RuntimeError("Missing Sparkle or incorrect public key.")
    return folder / "MacOS" / "SaidBy"


def start(app: Path, data: Path) -> dict:
    # Let the OS choose a free port and read it from this instance's log.
    log = data / "app.log"
    process = subprocess.Popen(
        [str(app), "--server", "--no-session"],
        env={**os.environ, "SPEECH_APP_DATA_DIR": str(data)},
    )
    try:
        for _ in range(180):
            if process.poll() is not None:
                raise RuntimeError(f"The packaged app exited with {process.returncode}.")
            if log.is_file():
                match = re.search(
                    r"listening on http://127\.0\.0\.1:(\d+)", log.read_text(encoding="utf-8")
                )
                if match:
                    with urlopen(f"http://127.0.0.1:{match[1]}/api/state", timeout=30) as response:
                        state = json.load(response)
                        if not isinstance(state, dict):
                            raise RuntimeError("The packaged app returned an invalid state.")
                        return state
            time.sleep(0.5)
        raise RuntimeError("Timed out starting the packaged app.")
    except Exception:
        if log.is_file():
            print(log.read_text(encoding="utf-8"), file=sys.stderr)
        raise
    finally:
        process.terminate()
        process.wait(timeout=15)


def main(version: str) -> None:
    key = os.environ.get("SPARKLE_PUBLIC_KEY", "")
    app = windows_app(version, key) if sys.platform == "win32" else mac_app(key)
    with tempfile.TemporaryDirectory() as data:
        state = start(app, Path(data))
    if state["app"]["version"] != version or state["app"]["can_update"]:
        raise RuntimeError("Unexpected app version or an updater active in server mode.")
    speaker = next(m for m in state["models"] if m["id"] == "pyannote-community-1")
    if not speaker["installed"] or speaker["source"] != "bundled":
        raise RuntimeError("The speaker model is not included.")
    print(f"The packaged app {version} starts and includes its speaker model.")


if __name__ == "__main__":
    main(sys.argv[1])
