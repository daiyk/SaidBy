"""Write build/nvidia_addon.json: which NVIDIA package belongs to this app.

The Windows app contains the processor-only PyTorch and offers the NVIDIA build
as an add-on, which it downloads from PyTorch's own server. The address and the
checksum come from uv.lock, so they always match the PyTorch and the Python in
the app. The sizes are asked from the server, which also shows that the file is
still there.
"""

from __future__ import annotations

import io
import json
import sys
import tomllib
import zipfile
from pathlib import Path
from typing import Any, Dict, Tuple
from urllib.parse import unquote
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from speech_app.nvidia_install import wanted  # noqa: E402

TARGET = ROOT / "build" / "nvidia_addon.json"

# What each CUDA build of PyTorch needs. Look these up again for a new build:
# * the driver, in NVIDIA's "CUDA Toolkit Release Notes", table "Minimum Required
#   Driver Version for CUDA Minor Version Compatibility";
# * the card generations, in torch.cuda.get_arch_list() of that build: sm_75 is
#   generation 7. cu126 ends at sm_90, so it cannot use the RTX 50 series (12).
CUDA_BUILDS: Dict[str, Dict[str, Any]] = {
    "cu126": {"min_cuda": 12000, "min_driver": "528.33", "generations": [5, 6, 7, 8, 9]},
}


class AddonError(RuntimeError):
    pass


def locked_wheel(lock: str, python: str) -> Tuple[str, str, str]:
    """Version, address and SHA-256 of the NVIDIA build of torch for Windows."""
    for package in tomllib.loads(lock)["package"]:
        if package["name"] != "torch" or "+cu" not in package["version"]:
            continue
        for wheel in package["wheels"]:
            if unquote(wheel["url"]).endswith(f"-{python}-{python}-win_amd64.whl"):
                kind, _, digest = wheel["hash"].partition(":")
                if kind != "sha256":
                    raise AddonError(f"uv.lock has no SHA-256 for {wheel['url']}")
                return package["version"], wheel["url"], digest
    raise AddonError(f"uv.lock has no NVIDIA build of torch for Windows and {python}.")


def requirements(version: str) -> Dict[str, Any]:
    build = version.split("+")[1]
    if build not in CUDA_BUILDS:
        raise AddonError(
            f"Add the driver and the cards that {build} needs to {Path(__file__).name}."
        )
    return CUDA_BUILDS[build]


class RemoteFile(io.RawIOBase):
    """Just enough of a file to read a package's table of contents from a server."""

    def __init__(self, url: str):
        self.url = url
        self.position = 0
        with urlopen(Request(url, method="HEAD"), timeout=60) as response:
            self.size = int(response.headers["Content-Length"])

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.position

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        self.position = (0, self.position, self.size)[whence] + offset
        return self.position

    def readinto(self, buffer: Any) -> int:
        last = min(self.size, self.position + len(buffer)) - 1
        if last < self.position:
            return 0
        request = Request(self.url, headers={"Range": f"bytes={self.position}-{last}"})
        with urlopen(request, timeout=60) as response:
            if response.status != 206:
                raise AddonError(f"The server cannot resume downloads: {self.url}")
            data = response.read()
        buffer[: len(data)] = data
        self.position += len(data)
        return len(data)


def sizes(url: str) -> Tuple[int, int]:
    """Bytes to download, and bytes the add-on takes once it is installed."""
    remote = RemoteFile(url)
    with zipfile.ZipFile(io.BufferedReader(remote, 1 << 20)) as package:
        return remote.size, sum(m.file_size for m in package.infolist() if wanted(m.filename))


def main() -> int:
    python = f"cp{sys.version_info.major}{sys.version_info.minor}"
    try:
        lock = (ROOT / "uv.lock").read_text(encoding="utf-8")
        version, url, sha256 = locked_wheel(lock, python)
        needs = requirements(version)
        size, unpacked_size = sizes(url)
    except (AddonError, OSError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    info = {"version": version, "python": python, "url": url, "sha256": sha256}
    info.update(size=size, unpacked_size=unpacked_size, **needs)
    TARGET.parent.mkdir(exist_ok=True)
    TARGET.write_text(json.dumps(info, indent=2), encoding="utf-8")
    print(
        f"NVIDIA add-on: torch {version} for {python}, {size / 1e9:.1f} GB to download, "
        f"{unpacked_size / 1e9:.1f} GB installed"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
