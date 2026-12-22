"""The NVIDIA add-on: detection, download, installation and choosing it at the start.

Nothing here needs a card, the internet or the real 2.6 GB package.
"""

import ctypes
import errno
import hashlib
import importlib.util
import io
import json
import sys
import threading
import time
import zipfile
from collections import namedtuple
from dataclasses import replace
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib import metadata
from pathlib import Path

import pytest

from speech_app import nvidia, nvidia_install
from speech_app.nvidia import Addon, AddonInfo, Card
from speech_app.nvidia_install import InstallError

from .test_app import OPTIONS, core, wait_for  # noqa: F401

PACKAGING = Path(__file__).resolve().parent.parent / "packaging"
CARD = Card("GeForce RTX 4090", generation=8, memory=16_000_000_000, cuda=13010)


def package(files=None) -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as out:
        for name, text in (
            files
            or {
                "torch/__init__.py": "NAME = 'add-on'\n" + "# filler\n" * 40_000,
                "torch/lib/torch_cuda.dll": "native",
                "torch/lib/torch_cuda.lib": "only for building",
                "torch/include/ATen/ATen.h": "only for building",
                "torch-9.dist-info/licenses/" + "deep/" * 60 + "LICENSE": "long path",
            }
        ).items():
            out.writestr(name, text)
    return buffer.getvalue()


@pytest.fixture
def server():
    """Serves one file and can misbehave. ``requests`` lists the ranges asked for."""

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            state = self.server.state
            wanted = self.headers.get("Range")
            state.requests.append(wanted)
            if state.status:
                self.send_error(state.status)
                return
            first = int(wanted[6:-1]) if wanted and state.ranges else 0
            body = state.data[first:]
            self.send_response(206 if first else 200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            if state.cuts:  # the connection breaks after this many bytes
                body = body[: state.cuts.pop(0)]
            self.wfile.write(body)

        def log_message(self, *args):
            pass

    class State:
        data, status, ranges = b"", 0, True

        def __init__(self):
            self.cuts, self.requests = [], []

    httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    httpd.state = State()
    httpd.state.data = package()
    httpd.state.url = f"http://127.0.0.1:{httpd.server_address[1]}/torch.whl"
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    yield httpd.state
    httpd.shutdown()
    httpd.server_close()


@pytest.fixture
def info(server, monkeypatch):
    monkeypatch.setattr(nvidia_install, "RETRY_SECONDS", (0, 0))
    return AddonInfo(
        version="9.0+cu126",
        python="cp313",
        url=server.url,
        sha256=hashlib.sha256(server.data).hexdigest(),
        size=len(server.data),
        unpacked_size=1000,
        min_cuda=12000,
        min_driver="528.33",
        generations=(5, 6, 7, 8, 9),
    )


@pytest.fixture
def root(tmp_path):
    return tmp_path / "nvidia-add-on"


def names(root):
    return sorted(p.name for p in root.iterdir() if p.name != nvidia.LOCK)


class Driver:
    """Answers like nvcuda.dll."""

    def __init__(self, count=1, init=0, broken=""):
        self.count, self.init, self.broken = count, init, broken

    def _set(self, name, pointer, value):
        if name == self.broken:
            return 999
        pointer._obj.value = value
        return 0

    def cuDriverGetVersion(self, out):
        return self._set("version", out, 12060)

    def cuInit(self, flags):
        return self.init

    def cuDeviceGetCount(self, out):
        return self._set("count", out, self.count)

    def cuDeviceGet(self, out, index):
        return self._set("device", out, 7)

    def cuDeviceGetName(self, buffer, size, device):
        assert device == 7
        buffer.value = b"GeForce GTX 1660"
        return 0

    def cuDeviceGetAttribute(self, out, attribute, device):
        assert (attribute, device) == (75, 7)
        return self._set("attribute", out, 7)

    def cuDeviceTotalMem_v2(self, out, device):
        assert isinstance(out._obj, ctypes.c_size_t)  # more than 4 GB must fit
        return self._set("memory", out, 6_000_000_000)


class TestDetection:
    def test_the_driver_is_asked(self):
        card = nvidia.detect_card(Driver)
        assert card == Card("GeForce GTX 1660", generation=7, memory=6_000_000_000, cuda=12060)

    def test_a_computer_without_an_nvidia_driver(self):
        def missing():
            raise OSError("nvcuda.dll not found")

        assert nvidia.detect_card(missing) is None

    @pytest.mark.parametrize(
        "driver", [{"count": 0}, {"init": 100}, {"broken": "attribute"}, {"broken": "version"}]
    )
    def test_a_driver_without_a_usable_card(self, driver):
        assert nvidia.detect_card(lambda: Driver(**driver)) is None

    @pytest.mark.parametrize(
        "changes,message",
        [
            ({}, ""),
            ({"generation": 5}, ""),
            ({"generation": 12}, "newer than this version of the app supports"),
            ({"generation": 3}, "too old for the add-on"),
            ({"memory": 4_294_967_296}, "less than 6 GB of memory"),
            ({"memory": 6_442_450_944}, ""),
            ({"cuda": 11080}, "Update it to version 528.33 or newer"),
        ],
    )
    def test_which_cards_and_drivers_fit(self, info, changes, message):
        problem = nvidia.problem_with(replace(CARD, **changes), info)
        assert message in problem and bool(problem) == bool(message)


class TestInfo:
    @pytest.fixture
    def file(self, tmp_path, monkeypatch):
        python = f"cp{sys.version_info.major}{sys.version_info.minor}"
        raw = {
            "version": "9.0+cu126",
            "python": python,
            "url": "https://x",
            "sha256": "0",
            "size": 1,
            "unpacked_size": 1,
            "min_cuda": 12000,
            "min_driver": "1",
            "generations": [8],
        }
        monkeypatch.setattr(metadata, "version", lambda name: "9.0")

        def write(**changes):
            target = tmp_path / "nvidia_addon.json"
            target.write_text(json.dumps({**raw, **changes}))
            return target

        return write

    def test_the_package_has_to_fit_the_app(self, file, tmp_path, monkeypatch):
        assert nvidia.load_info(file()).generations == (8,)
        assert nvidia.load_info(file(version="9.1+cu126")) is None  # another PyTorch
        assert nvidia.load_info(file(python="cp39")) is None  # another Python
        assert nvidia.load_info(tmp_path / "missing.json") is None  # macOS, Linux
        (tmp_path / "broken.json").write_text("{}")
        assert nvidia.load_info(tmp_path / "broken.json") is None
        monkeypatch.setattr(metadata, "version", lambda name: "9.0+cu126")
        assert nvidia.load_info(file()) is None  # the source, with the NVIDIA build


class TestInstall:
    def install(self, info, root, check=lambda folder: ""):
        reports = []
        nvidia_install.install(info, root, lambda *r: reports.append(r), check)
        return reports

    def test_download_unpack_and_test(self, info, root):
        seen = []

        def check(folder):
            seen.append(folder.name)
            assert not nvidia.is_installed(folder)
            return ""

        older = root / "torch-8.0+cu126-cp313"
        older.mkdir(parents=True)
        (older / nvidia.MARKER).write_text("{}")
        reports = self.install(info, root, check)
        folder = root / info.folder_name
        assert seen == [info.folder_name + ".unpacking"]  # tried before it gets its name
        assert names(root) == [info.folder_name]  # neither the download nor the old version
        assert nvidia.is_installed(folder)
        assert list(dict.fromkeys(r[0] for r in reports)) == [
            "download",
            "verify",
            "unpack",
            "test",
        ]
        assert ("download", info.size, info.size) in reports
        files = {p.name for p in nvidia.long_path(folder).rglob("*") if p.is_file()}
        assert files == {nvidia.MARKER, "__init__.py", "torch_cuda.dll", "LICENSE"}

    def test_a_lost_connection_is_resumed(self, info, root, server):
        server.cuts = [1000, 0, 5000]
        self.install(info, root)
        assert server.requests == [None, "bytes=1000-", "bytes=1000-", "bytes=6000-"]

    def test_an_earlier_download_is_continued(self, info, root, server):
        root.mkdir()
        partial = root / (info.folder_name + ".part")
        partial.write_bytes(server.data[:700])
        self.install(info, root)
        assert server.requests == ["bytes=700-"]

        nvidia.delete(root / info.folder_name)
        partial.write_bytes(server.data)  # complete, only the rest is missing
        self.install(info, root)
        assert server.requests == ["bytes=700-"]

    def test_a_server_that_cannot_resume(self, info, root, server):
        root.mkdir()
        (root / (info.folder_name + ".part")).write_bytes(b"x" * 700)
        server.ranges = False
        self.install(info, root)
        assert nvidia.is_installed(root / info.folder_name)

    def test_without_a_connection(self, info, root, server):
        server.cuts = [500] + [0] * 10
        with pytest.raises(InstallError, match="continues where it stopped"):
            self.install(info, root)
        assert names(root) == [info.folder_name + ".part"]
        assert len(server.requests) == 3  # gives up after a few attempts

    def test_the_server_refuses(self, info, root, server):
        server.status = 404
        with pytest.raises(InstallError, match="refused the download .404."):
            self.install(info, root)
        assert len(server.requests) == 1

    def test_a_different_file_is_not_downloaded(self, info, root, server):
        server.data += b"more"
        with pytest.raises(InstallError, match="offers a different file"):
            self.install(info, root)

    def test_a_damaged_download_is_deleted(self, info, root, server):
        server.data = server.data[:-1] + b"!"
        with pytest.raises(InstallError, match="damaged"):
            self.install(info, root)
        assert names(root) == []

    def test_not_enough_space(self, info, root, server, monkeypatch):
        usage = namedtuple("usage", "free")
        monkeypatch.setattr(nvidia_install.shutil, "disk_usage", lambda path: usage(400_000_000))
        with pytest.raises(InstallError, match="needs 0.5 GB, and 0.4 GB are free"):
            self.install(info, root)
        assert server.requests == []

    def test_the_disk_fills_up_while_unpacking(self, info, root, monkeypatch):
        def full(file, target, report):
            target.mkdir()
            (target / "torch_cpu.dll").write_bytes(b"half")
            raise OSError(errno.ENOSPC, "No space left on device")

        monkeypatch.setattr(nvidia_install, "unpack", full)
        with pytest.raises(OSError):
            self.install(info, root)
        assert names(root) == [info.folder_name + ".part"]  # complete, so kept

    def test_an_add_on_that_does_not_work_is_not_kept(self, info, root):
        with pytest.raises(InstallError, match="does not work on this computer: no kernel image"):
            self.install(info, root, lambda folder: "no kernel image")
        assert names(root) == [info.folder_name + ".part"]

    def test_a_package_cannot_write_elsewhere(self, info, root, server):
        server.data = package({"../outside.txt": "x"})
        info = replace(info, size=len(server.data), sha256=hashlib.sha256(server.data).hexdigest())
        with pytest.raises(InstallError, match="unexpected file name"):
            self.install(info, root)
        assert not (root.parent / "outside.txt").exists()

    @pytest.mark.skipif(sys.platform != "win32", reason="the add-on is for Windows")
    def test_only_one_installation_at_a_time(self, info, root):
        with nvidia.exclusive(root) as alone:
            assert alone
            with pytest.raises(InstallError, match="Another copy"):
                self.install(info, root)
            (root / "half.unpacking").mkdir()
            nvidia.tidy(root, info)  # must not touch the other copy's work
            assert names(root) == ["half.unpacking"]
        nvidia.tidy(root, info)
        assert names(root) == []


def write_torch(folder, code):
    (folder / "torch").mkdir(parents=True)
    (folder / "torch" / "__init__.py").write_text(code)
    return folder


class TestCheck:
    """The trial run in a separate process, with stand-ins for PyTorch."""

    def test_a_card_that_cannot_be_used(self, tmp_path):
        code = "def ones(*a, **k): raise RuntimeError('CUDA error: no kernel image\\nmore')\n"
        assert nvidia.check(write_torch(tmp_path, code)) == "CUDA error: no kernel image"

    def test_a_crash(self, tmp_path):
        assert "stopped unexpectedly (code 0x3)" in nvidia.check(
            write_torch(tmp_path, "import os; os._exit(3)")
        )

    def test_an_empty_folder_is_not_mistaken_for_the_add_on(self, tmp_path):
        assert nvidia.check(tmp_path) == "the app loaded its built-in PyTorch instead"

    def test_too_late_once_torch_is_loaded(self, tmp_path, monkeypatch):
        monkeypatch.setitem(sys.modules, "torch", object())
        before = list(sys.path)
        with pytest.raises(RuntimeError, match="already loaded"):
            nvidia.activate(tmp_path)
        assert sys.path == before

    def test_a_hanging_start(self, tmp_path, monkeypatch):
        monkeypatch.setattr(nvidia, "CHECK_SECONDS", 1)
        assert "in time" in nvidia.check(write_torch(tmp_path, "import time; time.sleep(60)"))


@pytest.fixture
def addon(info, root, monkeypatch):
    """The add-on on a computer with a suitable card; its trial run succeeds."""
    monkeypatch.setattr(nvidia, "detect_card", lambda: CARD)
    monkeypatch.setattr(nvidia, "check", lambda folder: "")
    monkeypatch.setattr(sys, "path", list(sys.path))
    # The real one refuses to work in this process, where torch may be loaded.
    monkeypatch.setattr(nvidia, "activate", lambda folder: sys.path.insert(0, str(folder)))
    return Addon(root, info, lambda: None)


def put_in_place(addon):
    addon.folder.mkdir(parents=True)
    (addon.folder / nvidia.MARKER).write_text("{}")


def use_worker(monkeypatch, code):
    """Replace the installation process with a few lines of Python."""
    monkeypatch.setattr(
        nvidia, "_self_command", lambda flag, root: [sys.executable, "-c", code, root]
    )


def wait_until(condition, timeout=20.0):
    deadline = time.time() + timeout
    while not condition():
        assert time.time() < deadline, "nothing happened"
        time.sleep(0.02)


class TestAddon:
    def state(self, addon):
        return addon.public(dismissed=False)["state"]

    def test_offered_until_answered(self, addon):
        addon.prepare()
        public = addon.public(dismissed=False)
        assert public["offer"] and public["can_install"] and public["card"] == "GeForce RTX 4090"
        public = addon.public(dismissed=True)
        assert not public["offer"] and public["can_install"]  # still in the settings

    def test_nothing_is_shown_without_a_card(self, addon, monkeypatch):
        monkeypatch.setattr(nvidia, "detect_card", lambda: None)
        addon.prepare()
        assert addon.public(dismissed=False) is None
        assert not addon.install()
        assert Addon(addon.root, None, lambda: None).public(dismissed=False) is None

    def test_an_old_driver_is_explained_instead(self, addon, monkeypatch):
        monkeypatch.setattr(nvidia, "detect_card", lambda: replace(CARD, cuda=11000))
        addon.prepare()
        public = addon.public(dismissed=False)
        assert not public["offer"] and "Update it to version 528.33" in public["problem"]
        assert not addon.install()

    def test_used_from_the_next_start_on(self, addon):
        put_in_place(addon)
        addon.prepare()
        assert self.state(addon) == "active"
        assert sys.path[0] == str(addon.folder)

    @pytest.mark.parametrize("missing_card", [True, False])
    def test_a_start_where_it_does_not_work(self, addon, monkeypatch, missing_card):
        put_in_place(addon)
        before = list(sys.path)
        if missing_card:
            monkeypatch.setattr(nvidia, "detect_card", lambda: None)
        else:
            monkeypatch.setattr(nvidia, "check", lambda folder: "cublas64_12.dll is missing.")
        addon.prepare()
        public = addon.public(dismissed=False)
        assert public["state"] == "failed" and sys.path == before
        expected = "No NVIDIA graphics card" if missing_card else "cublas64_12.dll is missing."
        assert expected in public["problem"] and ".." not in public["problem"]
        addon.remove()
        assert names(addon.root) == []

    def test_removed_at_the_next_start_while_in_use(self, addon, info):
        put_in_place(addon)
        addon.prepare()
        addon.remove()
        assert self.state(addon) == "removing" and addon.folder.is_dir()
        assert not addon.install()
        again = Addon(addon.root, info, lambda: None)
        again.prepare()
        assert self.state(again) == "none" and names(addon.root) == []

    def test_after_an_app_update_with_another_pytorch(self, addon, info):
        put_in_place(addon)
        (addon.folder / "torch.dll").write_bytes(b"0" * 5000)
        newer = Addon(addon.root, replace(info, version="9.1+cu126"), lambda: None)
        newer.prepare()
        public = newer.public(dismissed=False)
        assert public["state"] == "none" and public["offer"] and public["leftover_bytes"] > 5000
        newer.remove()
        assert names(addon.root) == []

    def test_install_reports_its_progress(self, addon, info, monkeypatch):
        use_worker(
            monkeypatch,
            f"""
import json, pathlib, sys, time
root = pathlib.Path(sys.argv[1])
print(json.dumps({{"event": "progress", "stage": "download", "done": 5, "total": 10}}), flush=True)
while not (root / "go").exists(): time.sleep(0.02)
folder = root / {info.folder_name!r}
folder.mkdir()
(folder / {nvidia.MARKER!r}).write_text("{{}}")
""",
        )
        addon.root.mkdir()
        addon.prepare()
        assert addon.install() and addon.installing and not addon.install()
        wait_until(lambda: addon.public(False)["done"] == 5)
        assert addon.public(False)["stage"] == "download"
        (addon.root / "go").touch()
        wait_until(lambda: not addon.installing)
        assert self.state(addon) == "ready"
        assert str(addon.folder) not in sys.path  # not before the next start

    def test_cancel_keeps_only_the_download(self, addon, info, monkeypatch):
        use_worker(
            monkeypatch,
            f"""
import json, pathlib, sys, time
root = pathlib.Path(sys.argv[1])
(root / {info.folder_name + ".part"!r}).write_bytes(b"0" * 300)
(root / {info.folder_name + ".unpacking"!r}).mkdir()
print(json.dumps({{"event": "progress", "stage": "unpack", "done": 1, "total": 2}}), flush=True)
time.sleep(60)
""",
        )
        addon.root.mkdir()
        addon.prepare()
        addon.install()
        wait_until(lambda: addon.public(False)["stage"] == "unpack")
        addon.cancel()
        wait_until(lambda: not addon.installing)
        public = addon.public(False)
        assert public["state"] == "none" and public["error"] == ""
        assert names(addon.root) == [info.folder_name + ".part"] and public["leftover_bytes"] == 300
        addon.remove()
        assert names(addon.root) == []

    def test_a_failure_is_shown_and_can_be_dismissed(self, addon, monkeypatch):
        use_worker(
            monkeypatch,
            "import json; print(json.dumps({'event': 'error', 'message': 'The disk is full.'}))",
        )
        addon.prepare()
        addon.install()
        wait_until(lambda: not addon.installing)
        assert addon.public(False)["error"] == "The disk is full."
        addon.cancel()
        assert addon.public(False)["error"] == "" and addon.public(False)["can_install"]


class TestInTheApp:
    @pytest.fixture
    def app(self, core, addon):  # noqa: F811
        addon.prepare()
        core.nvidia = addon
        return core

    def test_a_no_is_remembered(self, app):
        assert app.snapshot()["nvidia"]["offer"]
        app.dismiss_nvidia()
        assert not app.snapshot()["nvidia"]["offer"]
        from speech_app.core import AppCore

        assert AppCore().settings.nvidia_offer_dismissed

    def test_removing_it_does_not_bring_the_question_back(self, app):
        app.remove_nvidia()
        assert app.snapshot()["nvidia"]["can_install"] and not app.snapshot()["nvidia"]["offer"]

    def test_no_restart_during_an_installation(self, app, monkeypatch):
        from speech_app.core import UserError

        restarts = []
        with pytest.raises(UserError, match="Close the app and open it again"):
            app.restart()
        app.restarter = lambda: restarts.append(1)
        use_worker(monkeypatch, "import time; time.sleep(60)")
        app.install_nvidia()
        with pytest.raises(UserError, match="cannot be installed now"):
            app.install_nvidia()
        with pytest.raises(UserError, match="Wait for the current items"):
            app.restart()
        app.nvidia.cancel()
        wait_until(lambda: not app.busy())
        app.restart()
        assert restarts == [1]

    def test_no_job_loads_torch_before_the_choice(self, fakes, monkeypatch, tmp_path, wav):
        monkeypatch.setenv("SPEECH_APP_DATA_DIR", str(tmp_path / "data"))
        from speech_app.core import AppCore

        go_on = threading.Event()
        monkeypatch.setattr(Addon, "prepare", lambda self: go_on.wait(20))
        app = AppCore()
        app.store = fakes
        app.refresh_models()
        app.stage_files([str(wav)])
        app.start(OPTIONS)
        time.sleep(0.3)
        assert app.snapshot()["jobs"][0]["stage"] == "load" and app._pipeline is None
        go_on.set()
        assert wait_for(app)["status"] == "done"

    def test_a_broken_add_on_never_stops_the_app(self, fakes, monkeypatch, tmp_path):
        monkeypatch.setenv("SPEECH_APP_DATA_DIR", str(tmp_path / "data"))
        from speech_app.core import AppCore

        def fail(self):
            raise RuntimeError("surprise")

        monkeypatch.setattr(Addon, "prepare", fail)
        app = AppCore()
        wait_until(lambda: app.snapshot()["devices"] is not None)
        assert "cpu" in app.snapshot()["devices"]


class TestBuild:
    """The description of the add-on, written when the app is built."""

    @pytest.fixture(scope="class")
    def script(self):
        spec = importlib.util.spec_from_file_location("nvidia_addon", PACKAGING / "nvidia_addon.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module

    def test_the_lock_file_names_the_package(self, script):
        lock = (PACKAGING.parent / "uv.lock").read_text(encoding="utf-8")
        python = (PACKAGING.parent / ".python-version").read_text().strip().replace(".", "")
        version, url, sha256 = script.locked_wheel(lock, f"cp{python}")
        assert url.startswith("https://download") and "pytorch.org/" in url and len(sha256) == 64
        assert script.requirements(version)["min_cuda"] >= 11000
        with pytest.raises(script.AddonError, match="has no NVIDIA build"):
            script.locked_wheel(lock, "cp27")

    def test_the_app_itself_gets_the_small_pytorch(self):
        """Without the declared conflict, Windows would get the NVIDIA build."""
        import tomllib

        lock = tomllib.loads((PACKAGING.parent / "uv.lock").read_text(encoding="utf-8"))
        assert [
            {"package": "speech-speaker-recognition", "extra": "cuda"},
            {"package": "speech-speaker-recognition", "group": "packaging"},
        ] in lock["conflicts"]

    def test_a_new_cuda_version_has_to_be_looked_up(self, script):
        with pytest.raises(script.AddonError, match="that cu999 needs"):
            script.requirements("3.0+cu999")
