"""The C interface of WinSparkle 0.9.4 and the Windows installer file version."""

from __future__ import annotations

import ctypes as c
from ctypes import CFUNCTYPE, c_char_p, c_int, c_size_t, c_void_p, c_wchar_p
from pathlib import Path
from typing import Any, BinaryIO, Callable

# The config buffer is an output pointer. A c_wchar_p would convert it to a
# Python string before the read callback could fill it.
_Read = CFUNCTYPE(c_int, c_char_p, c_void_p, c_size_t, c_void_p)
_Write = CFUNCTYPE(None, c_char_p, c_wchar_p, c_void_p)
_Delete = CFUNCTYPE(None, c_char_p, c_void_p)
_Notify = CFUNCTYPE(None)
_Install = CFUNCTYPE(c_int, c_wchar_p)


class _Config(c.Structure):
    _fields_ = [("read", _Read), ("write", _Write), ("delete", _Delete), ("data", c_void_p)]


class WinSparkle:
    """Keep the C callbacks alive for as long as the library can call them."""

    def __init__(
        self,
        path: Path,
        install: Callable[[str], int],
        shutdown: Callable[[], None],
        dismissed: Callable[[], None],
    ):
        self.dll = dll = c.CDLL(str(path))  # __cdecl
        self.values: dict[bytes, str] = {}
        self.config = _Config(_Read(self._read), _Write(self._write), _Delete(self._delete), None)
        self.install = _Install(install)
        self.shutdown = _Notify(shutdown)
        self.dismissed = _Notify(dismissed)
        for name, args in (
            ("set_app_details", [c_wchar_p, c_wchar_p, c_wchar_p]),
            ("set_config_methods", [c.POINTER(_Config)]),
            ("set_automatic_check_for_updates", [c_int]),
            ("set_lang", [c_char_p]),
            ("set_appcast_url", [c_char_p]),
            ("set_eddsa_public_key", [c_char_p]),
            ("set_user_run_installer_callback", [_Install]),
            ("set_shutdown_request_callback", [_Notify]),
            ("set_update_dismissed_callback", [_Notify]),
            ("init", []),
            ("check_update_with_ui", []),
            ("cleanup", []),
        ):
            function = getattr(dll, "win_sparkle_" + name)
            function.argtypes = args
            function.restype = c_int if name == "set_eddsa_public_key" else None

    # WinSparkle serializes access to the config, including on its worker threads.
    def _read(self, name: bytes, buf: int, length: int, data: Any) -> int:
        value = self.values.get(name)
        if value is None:
            return 0
        text = c.create_unicode_buffer(value)
        if len(text) > length:  # in wchar_t, including the terminating zero
            return 0
        c.memmove(buf, text, c.sizeof(text))
        return 1

    def _write(self, name: bytes, value: str, data: Any) -> None:
        self.values[name] = value

    def _delete(self, name: bytes, data: Any) -> None:
        self.values.pop(name, None)

    def start(self, app: str, version: str, feed: str, key: str) -> None:
        dll = self.dll
        dll.win_sparkle_set_app_details("daiyk", app, version)
        dll.win_sparkle_set_config_methods(c.byref(self.config))
        dll.win_sparkle_set_automatic_check_for_updates(0)
        dll.win_sparkle_set_lang(b"en")
        dll.win_sparkle_set_appcast_url(feed.encode("ascii"))
        # Without an accepted key the library would install unsigned updates.
        if dll.win_sparkle_set_eddsa_public_key(key.encode("ascii")) != 1:
            raise ValueError("WinSparkle rejected the update key")
        dll.win_sparkle_set_user_run_installer_callback(self.install)
        dll.win_sparkle_set_shutdown_request_callback(self.shutdown)
        dll.win_sparkle_set_update_dismissed_callback(self.dismissed)
        dll.win_sparkle_init()


def temp_dir() -> Path:
    """Match WinSparkle's GetTempPathW even when TMP and TEMP disagree."""
    buf = c.create_unicode_buffer(261)
    length = c.WinDLL("kernel32", use_last_error=True).GetTempPathW(len(buf), buf)
    if not 0 < length < len(buf):
        raise OSError("Could not locate the Windows temporary folder")
    return Path(buf.value)


def lock_installer(path: Path) -> BinaryIO:
    """Deny writes and replacement while we check the version and wait for work."""
    import msvcrt

    def opener(name: str, flags: int) -> int:
        kernel = c.WinDLL("kernel32", use_last_error=True)
        create = kernel.CreateFileW
        create.argtypes = [c_wchar_p, c.c_uint, c.c_uint, c_void_p, c.c_uint, c.c_uint, c_void_p]
        create.restype = c_void_p
        # GENERIC_READ, FILE_SHARE_READ, OPEN_EXISTING
        handle = create(name, 0x80000000, 1, None, 3, 0, None)
        if handle == c_void_p(-1).value:
            raise c.WinError(c.get_last_error())
        try:
            return msvcrt.open_osfhandle(handle, flags)
        except OSError:
            kernel.CloseHandle(c_void_p(handle))
            raise

    return open(path, "rb", opener=opener)


def file_version(path: Path) -> tuple[int, int, int, int]:
    """Read VS_FIXEDFILEINFO from the signed executable without running it."""
    api = c.WinDLL("version", use_last_error=True)
    size = api.GetFileVersionInfoSizeW(str(path), None)
    if not size:
        raise c.WinError(c.get_last_error())
    data = c.create_string_buffer(size)
    if not api.GetFileVersionInfoW(str(path), 0, size, data):
        raise c.WinError(c.get_last_error())
    info = c.POINTER(c.c_uint32)()
    length = c.c_uint()
    if not api.VerQueryValueW(data, "\\", c.byref(info), c.byref(length)):
        raise ValueError("No installer version")
    if length.value < 16 or info[0] != 0xFEEF04BD:
        raise ValueError("Invalid installer version")
    # dwFileVersionMS and dwFileVersionLS each contain two 16-bit numbers.
    return info[2] >> 16, info[2] & 0xFFFF, info[3] >> 16, info[3] & 0xFFFF
