"""Exercise the actual ctypes callbacks on every platform, without loading a DLL."""

import base64
import ctypes
import json
import sys
import threading
from pathlib import Path
from unittest.mock import Mock
from uuid import uuid4

import pytest

from speech_app import APP_NAME, _winsparkle, paths, updates

KEY = base64.b64encode(bytes(range(32))).decode("ascii")
FEED = updates.RELEASES_URL + "/latest/download/appcast-windows.xml"


@pytest.fixture
def package(tmp_path, monkeypatch):
    monkeypatch.setenv("SPEECH_APP_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.setattr(sys, "_MEIPASS", str(tmp_path), raising=False)
    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setattr(_winsparkle, "temp_dir", lambda: tmp_path)
    folder = paths.resource_dir()
    (folder / "WinSparkle").mkdir(parents=True)
    (folder / "WinSparkle" / "WinSparkle.dll").touch()
    (folder / "update.json").write_text(json.dumps({"feed": FEED, "public_key": KEY}))
    return folder


@pytest.fixture
def dll(package, monkeypatch):
    library = Mock()
    library.win_sparkle_set_eddsa_public_key.return_value = 1
    monkeypatch.setattr(ctypes, "CDLL", Mock(return_value=library))
    monkeypatch.setattr(ctypes, "windll", Mock(), raising=False)
    monkeypatch.setattr(updates.webbrowser, "open", Mock())
    monkeypatch.setattr(updates.subprocess, "Popen", Mock())
    monkeypatch.setattr(updates, "__version__", "1.9.3")
    monkeypatch.setattr(_winsparkle, "lock_installer", lambda path: path.open("rb"))
    monkeypatch.setattr(_winsparkle, "file_version", Mock(return_value=(1, 10, 0, 0)))
    return library


def config(dll):
    pointer = dll.win_sparkle_set_config_methods.call_args.args[0]
    return ctypes.cast(pointer, ctypes.POINTER(_winsparkle._Config)).contents


def installer(dll, tmp_path):
    folder = tmp_path / f"Update-{uuid4()}"
    folder.mkdir()
    config(dll).write(b"UpdateTempDir", str(folder), None)
    file = folder / "SaidBy-1.10.0-windows-setup.exe"
    file.write_bytes(b"stand-in")
    return str(file)


def test_never_load_in_source_or_without_configuration(package, dll, monkeypatch):
    with monkeypatch.context() as source:
        source.setattr(sys, "frozen", False)
        assert updates.create(Mock(), Mock()) is None
    assert updates.create(Mock()) is None  # no native window to close
    filename = package / "update.json"
    for bad in ("", "{}", '{"feed":"missing key"}', '{"feed":"x","public_key":""}'):
        filename.write_text(bad)
        assert updates.create(Mock(), Mock()) is None
    filename.unlink()
    assert updates.create(Mock(), Mock()) is None
    filename.write_text(json.dumps({"feed": FEED, "public_key": KEY}))
    (package / "WinSparkle" / "WinSparkle.dll").unlink()
    assert updates.create(Mock(), Mock()) is None
    ctypes.CDLL.assert_not_called()


def test_first_check_is_manual_and_a_second_click_does_not_reset_it(package, dll):
    updater = updates.create(Mock(), Mock())
    assert isinstance(updater, updates.WinSparkleUpdater)
    ctypes.CDLL.assert_not_called()
    updater.check()
    updater.check()
    ctypes.CDLL.assert_called_once_with(str(package / "WinSparkle" / "WinSparkle.dll"))
    assert [call[0] for call in dll.method_calls] == [
        "win_sparkle_set_app_details",
        "win_sparkle_set_config_methods",
        "win_sparkle_set_automatic_check_for_updates",
        "win_sparkle_set_lang",
        "win_sparkle_set_appcast_url",
        "win_sparkle_set_eddsa_public_key",
        "win_sparkle_set_user_run_installer_callback",
        "win_sparkle_set_shutdown_request_callback",
        "win_sparkle_set_update_dismissed_callback",
        "win_sparkle_init",
        "win_sparkle_check_update_with_ui",
    ]
    dll.win_sparkle_set_app_details.assert_called_once_with("daiyk", APP_NAME, "1.9.3")
    dll.win_sparkle_set_automatic_check_for_updates.assert_called_once_with(0)
    dll.win_sparkle_set_lang.assert_called_once_with(b"en")
    dll.win_sparkle_set_appcast_url.assert_called_once_with(FEED.encode())
    dll.win_sparkle_set_eddsa_public_key.assert_called_once_with(KEY.encode())
    dll.win_sparkle_set_update_dismissed_callback.call_args.args[0]()
    updater.check()
    dll.win_sparkle_init.assert_called_once()
    assert dll.win_sparkle_check_update_with_ui.call_count == 2
    updater.finish(False)
    updater.check()
    dll.win_sparkle_cleanup.assert_called_once()
    assert dll.win_sparkle_check_update_with_ui.call_count == 2
    updates.webbrowser.open.assert_not_called()


def test_in_memory_settings(dll):
    updater = updates.create(Mock(), Mock())
    updater.check()
    settings = config(dll)
    text = ctypes.create_unicode_buffer(16)
    assert not settings.read(b"key", text, len(text), None)
    settings.write(b"key", "aü😀", None)
    assert not settings.read(b"key", text, 3, None)
    assert text.value == ""
    assert settings.read(b"key", text, len(text), None)
    assert text.value == "aü😀"
    settings.delete(b"key", None)
    assert not settings.read(b"key", text, len(text), None)
    updater.finish(False)
    assert not list(paths.data_dir().iterdir())


@pytest.mark.parametrize("error", [0, -1, OSError("DLL unavailable")])
def test_no_unsigned_fallback(dll, error):
    if isinstance(error, Exception):
        ctypes.CDLL.side_effect = error
    else:
        dll.win_sparkle_set_eddsa_public_key.return_value = error
    updater = updates.create(Mock(), Mock())
    updater.check()
    updater.finish(True)
    dll.win_sparkle_init.assert_not_called()
    dll.win_sparkle_check_update_with_ui.assert_not_called()
    updates.webbrowser.open.assert_called_once_with(updates.RELEASES_URL)
    updates.subprocess.Popen.assert_not_called()


@pytest.mark.parametrize("version", [(1, 9, 3, 0), (1, 8, 10, 0), (0, 0, 0, 0), OSError()])
def test_reject_old_or_unreadable_signed_installer(dll, tmp_path, version):
    shutdown = Mock()
    updater = updates.create(Mock(), shutdown)
    updater.check()
    filename = installer(dll, tmp_path)
    _winsparkle.file_version.side_effect = [version]
    accept = dll.win_sparkle_set_user_run_installer_callback.call_args.args[0]
    assert accept(filename) == -1  # 0 would run it with the unsigned feed's arguments
    dll.win_sparkle_set_shutdown_request_callback.call_args.args[0]()
    updater.finish(True)
    shutdown.assert_not_called()
    updates.subprocess.Popen.assert_not_called()


def test_install_only_after_shutdown_and_clean_on_relaunch(dll, tmp_path):
    shutdown = threading.Event()
    updater = updates.create(Mock(), shutdown.set)
    updater.check()
    filename = installer(dll, tmp_path)
    accept = dll.win_sparkle_set_user_run_installer_callback.call_args.args[0]
    assert accept(str(tmp_path / "other.exe")) == -1
    assert accept(filename + ".cmd") == -1
    assert accept(filename) == 1
    assert not shutdown.is_set()
    dll.win_sparkle_set_shutdown_request_callback.call_args.args[0]()
    assert shutdown.wait(5)
    updates.subprocess.Popen.assert_not_called()
    updater.finish(True)
    updater.finish(True)
    dll.win_sparkle_cleanup.assert_called_once()
    updates.subprocess.Popen.assert_called_once()
    assert updates.subprocess.Popen.call_args.args[0] == [
        filename,
        "/SILENT",
        "/NOCANCEL",
        "/NORESTART",
        "/UPDATE=1",
    ]
    marker = paths.data_dir() / "update-download.txt"
    assert marker.read_text(encoding="utf-8") == Path(filename).parent.name
    assert Path(filename).exists()
    updates.create(Mock(), Mock())
    assert not Path(filename).parent.exists() and not marker.exists()
    ctypes.CDLL.assert_called_once()


def test_quitting_by_hand_does_not_install(dll, tmp_path):
    updater = updates.create(Mock(), Mock())
    updater.check()
    filename = installer(dll, tmp_path)
    assert dll.win_sparkle_set_user_run_installer_callback.call_args.args[0](filename) == 1
    updater.finish(False)
    updates.subprocess.Popen.assert_not_called()


def test_a_dismissed_download_is_cleaned_before_another_check(dll, tmp_path):
    updater = updates.create(Mock(), Mock())
    updater.check()
    filename = installer(dll, tmp_path)
    dll.win_sparkle_set_update_dismissed_callback.call_args.args[0]()
    assert not Path(filename).parent.exists()
    updater.check()
    assert dll.win_sparkle_check_update_with_ui.call_count == 2
    updater.finish(False)


def test_a_still_running_installer_is_retried_next_launch(package, tmp_path, monkeypatch):
    folder = tmp_path / f"Update-{uuid4()}"
    folder.mkdir()
    installer = folder / "setup.exe"
    installer.touch()
    marker = paths.data_dir() / "update-download.txt"
    marker.write_text(folder.name)
    with monkeypatch.context() as setup:
        setup.setattr(Path, "unlink", Mock(side_effect=PermissionError("in use")))
        updates.create(Mock(), Mock())
        assert marker.exists() and installer.exists()
    updates.create(Mock(), Mock())
    assert not folder.exists() and not marker.exists()


@pytest.mark.parametrize("link", ["is_junction", "is_symlink"])
def test_linked_download_directories_are_never_used(dll, tmp_path, monkeypatch, link):
    updater = updates.create(Mock(), Mock())
    updater.check()
    filename = installer(dll, tmp_path)
    folder = Path(filename).parent
    monkeypatch.setattr(Path, link, lambda path: path == folder)
    assert dll.win_sparkle_set_user_run_installer_callback.call_args.args[0](filename) == -1
    updater.finish(True)
    updates.create(Mock(), Mock())
    assert Path(filename).exists()
    updates.subprocess.Popen.assert_not_called()


def test_a_tampered_marker_cannot_remove_unrelated_files(package, tmp_path):
    marker = paths.data_dir() / "update-download.txt"
    for folder in (tmp_path / "Update-other", tmp_path / "nested" / f"Update-{uuid4()}"):
        folder.mkdir(parents=True)
        target = folder / "program.exe"
        target.touch()
        marker.write_text(str(folder), encoding="utf-8")
        updates.create(Mock(), Mock())
        assert target.exists()
    folder = tmp_path / f"Update-{uuid4()}"
    target = folder / "keep" / "program.exe"
    target.parent.mkdir(parents=True)
    target.touch()
    marker.write_text(folder.name, encoding="utf-8")
    updates.create(Mock(), Mock())
    assert target.exists()


def test_late_checks_after_a_window_closed_do_nothing(dll):
    updater = updates.create(Mock(), Mock())
    updater.finish(False)
    updater.check()
    ctypes.CDLL.assert_not_called()


def test_installer_launch_failure_is_visible(dll, tmp_path):
    updater = updates.create(Mock(), Mock())
    updater.check()
    filename = installer(dll, tmp_path)
    assert dll.win_sparkle_set_user_run_installer_callback.call_args.args[0](filename) == 1
    updates.subprocess.Popen.side_effect = OSError("Installation blocked")
    updater.finish(True)
    message = ctypes.windll.user32.MessageBoxW
    message.assert_called_once()
    assert "Installation blocked" in message.call_args.args[1]


@pytest.mark.skipif(sys.platform != "win32", reason="Windows sharing modes")
def test_installer_cannot_be_changed_while_waiting_for_work(tmp_path):
    file = tmp_path / "setup ü.exe"
    file.write_bytes(b"not an executable")
    with _winsparkle.lock_installer(file):
        with pytest.raises(OSError):
            _winsparkle.file_version(file)
        with pytest.raises(PermissionError):
            file.write_bytes(b"changed")
        with pytest.raises(PermissionError):
            file.unlink()
        assert file.read_bytes() == b"not an executable"
    file.unlink()
