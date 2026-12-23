"""Which graphics hardware this computer has, for the settings page.

This only describes the hardware. Whether the models can run on it is decided in
``speech_pipeline.devices``.
"""

from __future__ import annotations

import ctypes
import logging
import re
import subprocess
import sys
from typing import Any, Dict, List

logger = logging.getLogger(__name__)

_MAKERS = {0x10DE: "nvidia", 0x8086: "intel", 0x1002: "amd", 0x1022: "amd"}
_SOFTWARE = 2  # Windows' own stand-in for a missing card or driver


def clean_name(name: str) -> str:
    """As people write it: "Intel(R) Iris(R) Xe Graphics (iGPU)" without the brackets."""
    name = re.sub(r"\((R|TM|C|iGPU|dGPU)\)", " ", name, flags=re.IGNORECASE)
    return " ".join(name.split())


def detect() -> List[Dict[str, Any]]:
    """Name, maker and own memory in bytes of each card or built-in graphics.

    Empty where it is not known, as on Linux. Needs no internet and takes a few
    milliseconds.
    """
    try:
        if sys.platform == "win32":
            return _windows()
        if sys.platform == "darwin":
            return _mac()
    except Exception as exc:  # only a description, never worth an error
        logger.warning("Could not list the graphics hardware: %s", exc)
    return []


def _mac() -> List[Dict[str, Any]]:
    command = ["/usr/sbin/sysctl", "-n", "machdep.cpu.brand_string"]
    chip = subprocess.run(command, capture_output=True, text=True, timeout=5).stdout.strip()
    # The graphics of Apple's chips have no name of their own.
    return [{"name": chip, "maker": "apple", "memory": 0}] if chip.startswith("Apple") else []


class _Description(ctypes.Structure):  # DXGI_ADAPTER_DESC1
    _fields_ = [
        ("name", ctypes.c_wchar * 128),
        ("vendor", ctypes.c_uint32),
        ("device", ctypes.c_uint32),
        ("subsystem", ctypes.c_uint32),
        ("revision", ctypes.c_uint32),
        ("own_memory", ctypes.c_size_t),
        ("own_system_memory", ctypes.c_size_t),
        ("shared_memory", ctypes.c_size_t),
        ("id", ctypes.c_uint64),
        ("flags", ctypes.c_uint32),
    ]


def _windows() -> List[Dict[str, Any]]:
    """Ask DXGI, the part of Windows that knows the graphics hardware in use."""

    def call(thing: ctypes.c_void_p, number: int, *arguments: Any) -> int:
        """Call a method of a COM object by its place in the interface."""
        methods = ctypes.cast(thing, ctypes.POINTER(ctypes.POINTER(ctypes.c_void_p)))[0]
        kinds = [type(a) if isinstance(a, ctypes.c_uint) else ctypes.c_void_p for a in arguments]
        function = ctypes.WINFUNCTYPE(  # type: ignore[attr-defined]
            ctypes.c_long, ctypes.c_void_p, *kinds
        )(methods[number])
        return int(function(thing, *arguments))

    release, enum_adapters, get_description = 2, 12, 10
    # IDXGIFactory1: 770aae78-f26f-4dba-a829-253c83d1b387
    wanted = (ctypes.c_ubyte * 16).from_buffer_copy(
        bytes.fromhex("78ae0a776ff2ba4da829253c83d1b387")
    )
    library = ctypes.WinDLL("dxgi.dll", winmode=0x800)  # type: ignore[attr-defined]
    factory = ctypes.c_void_p()
    code = library.CreateDXGIFactory1(ctypes.byref(wanted), ctypes.byref(factory))
    if code:
        raise OSError(f"CreateDXGIFactory1 answered with {code & 0xFFFFFFFF:#x}")
    found: Dict[int, Dict[str, Any]] = {}
    try:
        for number in range(32):
            adapter = ctypes.c_void_p()
            if call(factory, enum_adapters, ctypes.c_uint(number), ctypes.byref(adapter)):
                break  # there are no more
            try:
                about = _Description()
                failed = call(adapter, get_description, ctypes.byref(about))
            finally:
                call(adapter, release)
            if failed or about.flags & _SOFTWARE:
                continue
            found[about.id] = {
                "name": clean_name(about.name),
                "maker": _MAKERS.get(about.vendor, ""),
                "memory": int(about.own_memory),
            }
    finally:
        call(factory, release)
    return list(found.values())
