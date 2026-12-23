"""Prepare the optional Windows updater. Only the public key goes into the app."""

from __future__ import annotations

import base64
import hashlib
import io
import json
import os
import sys
import urllib.request
import zipfile
from pathlib import Path

BUILD = Path(__file__).resolve().parent.parent / "build"
VERSION = "0.9.4"
NAME = f"WinSparkle-{VERSION}"
URL = f"https://github.com/vslavik/winsparkle/releases/download/v{VERSION}/{NAME}.zip"
SHA256 = "6037df37fc263bd1650a1c4949681a9d40ffe991d01f35892a406cb5d103c976"
FEED = "https://github.com/daiyk/SaidBy/releases/latest/download/appcast-windows.xml"


def prepare(build: Path, key: str) -> None:
    config = build / "update.json"
    # A previous build may have used a different key, or this one may have none.
    config.unlink(missing_ok=True)
    if not key:
        print("SPARKLE_PUBLIC_KEY is not set. The app will link to the releases page.")
        return
    try:
        decoded = base64.b64decode(key, validate=True)
    except ValueError:
        decoded = b""
    if len(decoded) != 32:
        raise ValueError("SPARKLE_PUBLIC_KEY must be a base64-encoded 32-byte public key.")

    build.mkdir(parents=True, exist_ok=True)
    archive = build / f"{NAME}.zip"
    if archive.is_file():
        data = archive.read_bytes()
    else:
        print(f"Fetching {URL}")
        with urllib.request.urlopen(URL, timeout=120) as response:
            data = response.read()
    if hashlib.sha256(data).hexdigest() != SHA256:
        archive.unlink(missing_ok=True)
        raise ValueError(f"Wrong SHA-256 for {NAME}.zip. Refusing to use it.")
    if not archive.exists():
        archive.write_bytes(data)

    target = build / "WinSparkle"
    target.mkdir(exist_ok=True)
    with zipfile.ZipFile(io.BytesIO(data)) as release:
        for member in ("x64/Release/WinSparkle.dll", "COPYING", "COPYING.expat"):
            (target / Path(member).name).write_bytes(release.read(f"{NAME}/{member}"))
    config.write_text(json.dumps({"feed": FEED, "public_key": key}) + "\n", encoding="utf-8")
    print(f"Prepared {NAME} and {config}")


if __name__ == "__main__":
    try:
        prepare(BUILD, os.environ.get("SPARKLE_PUBLIC_KEY", ""))
    except (OSError, ValueError, KeyError, zipfile.BadZipFile) as exc:
        sys.exit(f"Cannot prepare WinSparkle: {exc}")
