"""The app behind the window: staging, jobs, results, settings and the local server."""

import http.client
import json
import sys
import time

import pytest

from speech_pipeline import catalog
from speech_pipeline import store as store_module

from .conftest import FakeTranscriber, install, write_media

OPTIONS = {"mode": "diarize", "asr_model": "fake-asr", "diarization_model": "fake-diar"}


@pytest.fixture
def core(fakes, monkeypatch, tmp_path):
    monkeypatch.setenv("SPEECH_APP_DATA_DIR", str(tmp_path / "data"))
    # Whatever card this computer has must not change the tests.
    monkeypatch.setattr("speech_app.paths.nvidia_info_file", lambda: tmp_path / "none.json")
    from speech_app.core import AppCore

    app = AppCore()
    app.store = fakes
    app.refresh_models()
    return app


def wait_for(core, job_id=None, timeout=20.0):
    """Wait until the given job (or every job) has stopped, and return it."""
    deadline = time.time() + timeout
    while time.time() < deadline:
        jobs = [j for j in core.snapshot()["jobs"] if job_id in (None, j["id"])]
        if jobs and all(j["status"] not in ("queued", "running") for j in jobs):
            return jobs[0]
        time.sleep(0.02)
    raise AssertionError("the job did not finish")


def run_one(core, path, **options):
    core.stage_files([str(path)])
    assert core.start({**OPTIONS, **options}) == 1
    return wait_for(core)


def set_devices(core, devices):
    # Let the startup scan finish so it cannot overwrite the test's device list.
    with core._changed:
        assert core._changed.wait_for(lambda: core._devices is not None, timeout=20)
        core._devices = devices


class TestStaging:
    def test_files_are_checked_when_added(self, core, wav, video, tmp_path):
        notes = tmp_path / "notes.txt"
        notes.write_text("hello")
        broken = tmp_path / "broken.mp4"
        broken.write_bytes(b"nope")
        silent = write_media(tmp_path / "silent.mov", video_seconds=1.0, with_audio=False)
        core.stage_files([str(p) for p in (wav, video, notes, broken, silent, tmp_path / "gone.mp3")])
        staged = {s["name"]: s for s in core.snapshot()["staged"]}
        assert staged["in.wav"]["error"] == "" and staged["in.wav"]["kind"] == "audio"
        assert staged["in.wav"]["duration"] == pytest.approx(3.0, abs=0.01)
        assert staged[video.name]["kind"] == "video"
        assert staged["notes.txt"]["error"] == "This file type is not supported."
        assert "could not be read" in staged["broken.mp4"]["error"]
        assert staged["silent.mov"]["error"] == "This file has no audio track."
        assert staged["gone.mp3"]["error"] == "File not found."

    def test_a_folder_adds_its_media_files_once(self, core, wav):
        (wav.parent / "notes.txt").write_text("x")
        core.stage_files([str(wav.parent)])
        core.stage_files([str(wav)])
        assert [s["name"] for s in core.snapshot()["staged"]] == ["in.wav"]
        core.unstage()
        assert core.snapshot()["staged"] == []


class TestJobs:
    def test_a_job_runs_and_its_result_can_be_read(self, core, wav):
        job = run_one(core, wav, min_speakers="2", max_speakers=3, language="auto")
        assert job["status"] == "done" and job["progress"] == 1.0 and job["has_audio"]
        assert job["summary"]["speakers"] == 2 and job["summary"]["segments"] == 2
        assert job["options"]["min_speakers"] == 2 and job["options"]["language"] is None

        loaded = core.result(job["id"])
        assert loaded["formats"] == ["srt", "vtt", "json", "txt", "maxqda", "nvivo"]
        assert [(s["speaker"], s["text"]) for s in loaded["result"]["segments"]] == [
            ("Speaker 1", "Hello there."), ("Speaker 2", "How are you?"),
        ]
        assert core.audio_file(job["id"]).stat().st_size > 1000
        assert core.snapshot()["staged"] == []
        assert core.settings.asr_model == "fake-asr"  # remembered for next time

    def test_clip_and_plain_text(self, core, wav):
        job = run_one(core, wav, mode="transcribe", start=1, duration="1.5")
        loaded = core.result(job["id"])
        assert loaded["formats"] == ["txt"] and loaded["result"]["offset"] == 1.0
        assert loaded["result"]["segments"][0]["start"] == pytest.approx(1.1)
        assert FakeTranscriber.instances[-1].calls[-1]["seconds"] == pytest.approx(1.5)

    def test_a_device_that_is_gone_does_not_stop_a_job(self, core, wav):
        set_devices(core, None)  # simulate a choice made before detection finishes
        job = run_one(core, wav, device="intel")
        assert job["options"]["device"] == "intel"
        assert job["status"] == "done" and FakeTranscriber.instances[-1].device != "intel"

    def test_the_settings_say_what_jobs_run_on(self, core, wav):
        core.update_settings({"device": "cpu"})
        set_devices(core, ["mps", "cpu"])
        assert run_one(core, wav)["options"]["device"] == "cpu"
        # a choice for one job does not change the settings
        core.stage_files([str(wav)])
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(core, "_run", lambda job: core._finish(job, "done"))
            core.start({**OPTIONS, "device": "mps"})
            assert wait_for(core)["options"]["device"] == "mps"
        assert core.settings.device == "cpu"

    def test_a_card_in_the_settings_that_is_gone_is_ignored(self, core, wav):
        from speech_app.core import UserError

        core.update_settings({"device": "cuda"})
        set_devices(core, ["cpu"])
        assert run_one(core, wav)["options"]["device"] == "auto"
        core.stage_files([str(wav)])
        with pytest.raises(UserError, match="not available"):
            core.start({**OPTIONS, "device": "cuda"})

    def test_a_finished_job_says_what_stayed_on_the_processor(self, core, wav, monkeypatch):
        from speech_pipeline.intel import IntelGpu

        assert run_one(core, wav)["summary"]["note"] == ""
        monkeypatch.setattr("speech_pipeline.intel.find", lambda: IntelGpu("GPU.0", "Iris Xe", 4608.0))
        set_devices(core, ["intel", "cpu"])
        note = run_one(core, wav, device="intel")["summary"]["note"]
        assert note == (
            "Fake Asr runs on the processor: it does not use Intel graphics. "
            "Fake Diar runs on the processor: it does not use Intel graphics."
        )

    def test_models_stay_loaded_between_jobs(self, core, wav):
        run_one(core, wav)
        run_one(core, wav)
        assert len(FakeTranscriber.instances) == 1
        run_one(core, wav, asr_model="fake-asr-b")
        assert [e.spec.id for e in FakeTranscriber.instances] == ["fake-asr", "fake-asr-b"]

    @pytest.mark.parametrize(
        "options,message",
        [
            ({"asr_model": "whisper-tiny"}, "Whisper tiny is not downloaded yet"),
            ({"asr_model": ""}, "Download a speech model first"),
            ({"diarization_model": ""}, "needs a speaker model"),
            ({"mode": "everything"}, "Choose what you need"),
            ({"min_speakers": 4, "max_speakers": 2}, "larger than the largest"),
            ({"min_speakers": "many"}, "whole number"),
            ({"start": -3}, "cannot be negative"),
            ({"asr_model": "fake-asr-b", "language": "sv"}, "does not support that language"),
        ],
    )
    def test_options_are_checked_with_plain_messages(self, core, wav, options, message):
        from speech_app.core import UserError

        core.stage_files([str(wav)])
        with pytest.raises(UserError, match=message):
            core.start({**OPTIONS, **options})
        assert core.snapshot()["jobs"] == []  # nothing was started

    def test_nothing_to_start(self, core):
        from speech_app.core import UserError

        with pytest.raises(UserError, match="Add an audio or video file first"):
            core.start(OPTIONS)

    def test_a_failure_is_reported_and_can_be_retried(self, core, wav):
        from unittest.mock import patch

        with patch.object(FakeTranscriber, "transcribe", side_effect=RuntimeError("out of memory")):
            job = run_one(core, wav)
        assert job["status"] == "error" and "out of memory" in job["error"]
        core.retry_job(job["id"])
        assert wait_for(core, job["id"])["status"] == "done"

    def test_cancel_and_remove(self, core, wav):
        from speech_app.core import UserError

        core.stage_files([str(wav)])
        core.start(OPTIONS)
        job_id = core.snapshot()["jobs"][0]["id"]
        core.cancel_job(job_id)
        job = wait_for(core, job_id)
        assert job["status"] in ("cancelled", "done")  # the stand-in model is instant
        core.remove_job(job_id)
        assert core.snapshot()["jobs"] == []
        with pytest.raises(UserError, match="no longer exists"):
            core.result(job_id)

    def test_history_survives_a_restart(self, core, wav, fakes):
        from speech_app.core import AppCore

        job = run_one(core, wav)
        again = AppCore()
        again.store = fakes
        restored = again.snapshot()["jobs"]
        assert [j["id"] for j in restored] == [job["id"]] and restored[0]["status"] == "done"
        assert again.result(job["id"])["result"]["speakers"] == ["Speaker 1", "Speaker 2"]
        again.clear_finished()
        assert again.snapshot()["jobs"] == [] and again.audio_file(job["id"]) is None


class TestResults:
    def test_rename_a_speaker(self, core, wav):
        from speech_app.core import UserError

        job = run_one(core, wav)
        core.rename_speaker(job["id"], "Speaker 2", "  Ada   Lovelace ")
        data = core.result(job["id"])["result"]
        assert data["speakers"] == ["Speaker 1", "Ada Lovelace"]  # order kept, so colours stay
        assert data["segments"][1]["speaker"] == "Ada Lovelace"
        core.rename_speaker(job["id"], "Speaker 1", "Ada Lovelace")  # same name: merged
        assert core.result(job["id"])["result"]["speakers"] == ["Ada Lovelace"]
        with pytest.raises(UserError, match="not in this transcript"):
            core.rename_speaker(job["id"], "Nobody", "X")
        with pytest.raises(UserError, match="needs a name"):
            core.rename_speaker(job["id"], "Ada Lovelace", "   ")

    def test_export(self, core, wav, tmp_path):
        from speech_app.core import UserError

        job = run_one(core, wav)
        srt = core.export_text(job["id"], "srt")
        assert srt["name"] == "in.srt" and "00:00:00,100 --> 00:00:00,900\nSpeaker 1: Hello there." in srt["text"]
        assert json.loads(core.export_text(job["id"], "json")["text"])["language"] == "en"
        saved = core.export_to_file(job["id"], "vtt", str(tmp_path / "out" / "talk"))
        assert saved.endswith("talk.vtt") and "WEBVTT" in open(saved).read()
        with pytest.raises(UserError, match="not available"):
            core.export_text(job["id"], "docx")
        with pytest.raises(UserError, match="Choosing a location"):
            core.export_to_file(job["id"], "srt")  # no file dialog outside the window

    def test_export_all_avoids_name_clashes(self, core, wav, tmp_path):
        run_one(core, wav)
        run_one(core, wav, mode="transcribe")
        answer = core.export_all("srt", str(tmp_path / "all"))
        assert answer["saved"] == 2
        assert sorted(p.name for p in (tmp_path / "all").iterdir()) == ["in.srt", "in.txt"]

    def test_research_formats_do_not_replace_the_plain_text(self, core, wav, tmp_path):
        job = run_one(core, wav)
        assert core.export_text(job["id"], "maxqda")["name"] == "in_maxqda.txt"
        assert core.export_text(job["id"], "nvivo")["text"].startswith(
            "00:00:00.1-00:00:00.9\tSpeaker 1\tHello there."
        )
        core.export_all("txt", str(tmp_path / "all"))
        core.export_all("nvivo", str(tmp_path / "all"))
        assert sorted(p.name for p in (tmp_path / "all").iterdir()) == ["in.txt", "in_nvivo.txt"]

    def test_auto_save_next_to_the_source(self, core, wav):
        core.update_settings({"auto_save": True, "auto_save_format": "vtt"})
        job = run_one(core, wav)
        assert job["summary"]["saved_to"] == str(wav.with_suffix(".vtt"))
        assert "WEBVTT" in wav.with_suffix(".vtt").read_text()


class TestKeepAwake:
    def test_held_only_while_a_job_runs(self, core, wav, monkeypatch):
        from contextlib import contextmanager

        events = []

        @contextmanager
        def spy(reason):
            events.append("hold")
            yield
            events.append(f"release after {len(FakeTranscriber.instances)} model load")

        monkeypatch.setattr("speech_app.core.keep_awake", spy)
        assert events == []
        run_one(core, wav)
        deadline = time.time() + 5  # the job is reported as done a moment earlier
        while len(events) < 2 and time.time() < deadline:
            time.sleep(0.01)
        assert events == ["hold", "release after 1 model load"]

    def test_a_missing_system_service_does_not_stop_the_work(self, monkeypatch):
        from speech_app import keep_awake

        def unavailable(reason):
            raise RuntimeError("no such service")

        for name in ("_hold_macos", "_hold_windows", "_hold_linux"):
            monkeypatch.setattr(keep_awake, name, unavailable)
        with keep_awake.keep_awake("test"):
            done = True
        assert done

    def test_released_when_the_work_fails(self, monkeypatch):
        from speech_app import keep_awake

        released = []
        for name in ("_hold_macos", "_hold_windows", "_hold_linux"):
            monkeypatch.setattr(keep_awake, name, lambda reason: lambda: released.append(reason))
        with pytest.raises(ValueError):
            with keep_awake.keep_awake("test"):
                raise ValueError
        assert released == ["test"]


class TestSettingsAndModels:
    def test_settings_are_saved_and_the_token_stays_private(self, core, fakes):
        from speech_app import paths
        from speech_app.core import AppCore

        core.update_settings({"huggingface_token": " hf_secret ", "mode": "nonsense", "unknown": 1})
        public = core.snapshot()["settings"]
        assert public["has_token"] is True and "huggingface_token" not in public
        assert "hf_secret" not in json.dumps(core.snapshot())
        assert public["mode"] == "diarize"  # invalid values fall back
        assert paths.settings_file().stat().st_mode & 0o077 == 0 or sys.platform == "win32"
        assert AppCore().settings.huggingface_token == "hf_secret"

    def test_the_graphics_have_names(self, core, monkeypatch):
        from speech_pipeline.intel import IntelGpu

        gpu = IntelGpu("GPU.0", "Intel(R) Iris(R) Xe Graphics (iGPU)", 4608.0)
        monkeypatch.setattr("speech_pipeline.intel.find", lambda: gpu)
        assert core._names_of(["intel", "cpu"]) == {"intel": "Intel Iris Xe Graphics"}
        assert core._names_of(["cpu"]) == {}
        assert set(core.snapshot()["graphics"]) == {"hardware", "names"}

    def test_the_graphics_hardware_is_listed(self, monkeypatch):
        from speech_app import graphics

        for card in graphics.detect():  # whatever this computer has
            assert card["name"] and card["memory"] >= 0
            assert card["maker"] in ("", "nvidia", "intel", "amd", "apple")

        def broken():
            raise OSError("no answer")

        monkeypatch.setattr(graphics, "_windows", broken)
        monkeypatch.setattr(graphics, "_mac", broken)
        assert graphics.detect() == []

    def test_the_best_installed_model_is_preselected(self, core):
        selection = core.snapshot()["selection"]
        assert selection == {"asr_model": "fake-asr", "diarization_model": "fake-diar"}
        core.update_settings({"asr_model": "fake-asr-b"})
        assert core.snapshot()["selection"]["asr_model"] == "fake-asr-b"

    def test_download_and_remove_a_model(self, core, fakes, monkeypatch):
        from speech_app.core import UserError

        core.remove_model("fake-asr-b")
        assert not next(m for m in core.snapshot()["models"] if m["id"] == "fake-asr-b")["installed"]

        script = (
            "import json, os, sys\n"
            "open(os.path.join(sys.argv[2], 'weights.bin'), 'wb').write(b'0')\n"
            "print(json.dumps({'event': 'progress', 'done': 1, 'total': 1}))\n"
        )
        monkeypatch.setattr(
            store_module, "worker_command",
            lambda model_id, target: [sys.executable, "-c", script, model_id, str(target)],
        )
        core.download_model("fake-asr-b")
        deadline = time.time() + 20
        while time.time() < deadline:
            row = next(m for m in core.snapshot()["models"] if m["id"] == "fake-asr-b")
            if row["installed"] and row["download"] is None:
                break
            time.sleep(0.02)
        assert row["installed"] and row["removable"]

        with pytest.raises(UserError, match="needs a Hugging Face access token"):
            core.download_model("pyannote-community-1")
        with pytest.raises(UserError, match="Unknown model"):
            core.download_model("nope")

    def test_a_failed_download_shows_its_reason(self, core, monkeypatch):
        core.remove_model("fake-asr-b")
        script = "import json, sys; print(json.dumps({'event': 'error', 'message': 'ConnectionError: offline'})); sys.exit(1)"
        monkeypatch.setattr(
            store_module, "worker_command",
            lambda model_id, target: [sys.executable, "-c", script, model_id, str(target)],
        )
        core.download_model("fake-asr-b")
        deadline = time.time() + 20
        while time.time() < deadline:
            download = next(m for m in core.snapshot()["models"] if m["id"] == "fake-asr-b")["download"]
            if download and download["state"] == "error":
                break
            time.sleep(0.02)
        assert "Check the internet connection" in download["error"]
        core.cancel_download("fake-asr-b")  # dismisses the message
        assert next(m for m in core.snapshot()["models"] if m["id"] == "fake-asr-b")["download"] is None

    def test_links_are_limited_to_known_sites(self, core, monkeypatch):
        from speech_app.core import UserError

        opened = []
        monkeypatch.setattr("webbrowser.open", opened.append)
        core.open_link("https://huggingface.co/pyannote/speaker-diarization-community-1")
        core.open_link(catalog.get("nemotron-3-diarization").license_url)
        with pytest.raises(UserError):
            core.open_link("https://example.com/")
        with pytest.raises(UserError):
            core.open_link("file:///etc/passwd")
        assert len(opened) == 2


class TestUpdates:
    class Updater:
        checks = 0

        def check(self):
            self.checks += 1

    def test_without_an_updater_the_releases_page_opens(self, core, monkeypatch):
        opened = []
        monkeypatch.setattr("speech_app.core.webbrowser.open", opened.append)
        assert core.snapshot()["app"]["can_update"] is False
        core.check_for_updates()
        assert opened == ["https://github.com/daiyk/SaidBy/releases"]

    def test_no_update_while_work_is_running(self, core, wav, monkeypatch):
        import threading

        from speech_app.core import UserError

        core.updater = self.Updater()
        assert core.snapshot()["app"]["can_update"] is True
        running, go_on = threading.Event(), threading.Event()
        original = FakeTranscriber.transcribe

        def slow(self, *args, **kwargs):
            running.set()
            assert go_on.wait(10)
            return original(self, *args, **kwargs)

        monkeypatch.setattr(FakeTranscriber, "transcribe", slow)
        core.stage_files([str(wav)])
        core.start(OPTIONS)
        assert running.wait(10) and core.busy()
        with pytest.raises(UserError, match="Wait for the current items to finish"):
            core.check_for_updates()
        assert core.updater.checks == 0
        go_on.set()
        wait_for(core)
        assert not core.busy()
        core.check_for_updates()
        assert core.updater.checks == 1

    def test_only_the_packaged_app_updates_itself(self):
        from speech_app import updates

        assert updates.create(lambda: False) is None

    def test_windows_install_waits_for_the_queue_and_rejects_new_work(self, core, wav, monkeypatch):
        import threading
        from unittest.mock import Mock

        from speech_app import updates
        from speech_app.core import UserError

        core.updater = Mock(spec=updates.WinSparkleUpdater)
        running, resume, finished = threading.Event(), threading.Event(), threading.Event()
        original = FakeTranscriber.transcribe

        def slow(self, *args, **kwargs):
            running.set()
            assert resume.wait(10)
            return original(self, *args, **kwargs)

        def install():
            core.wait_for_update()
            finished.set()

        monkeypatch.setattr(FakeTranscriber, "transcribe", slow)
        core.stage_files([str(wav)])
        core.start(OPTIONS)
        assert running.wait(10)
        core.stage_files([str(wav)])
        core.start(OPTIONS)
        core.check_for_updates()
        core.updater.check.assert_called_once()
        threading.Thread(target=install, daemon=True).start()
        try:
            with core._changed:
                assert core._changed.wait_for(lambda: core.snapshot()["app"]["updating"], 5)
            assert not finished.is_set()
            with pytest.raises(UserError, match="update"):
                core.start(OPTIONS)
            with pytest.raises(UserError, match="update"):
                core.install_nvidia()
            with pytest.raises(UserError, match="update"):
                core.download_model("fake-asr")
            with pytest.raises(UserError, match="update"):
                core.restart()
        finally:
            resume.set()
        assert finished.wait(10)
        assert [j["status"] for j in core.snapshot()["jobs"]] == ["done", "done"]

    def test_windows_install_waits_for_a_model_download(self, core, monkeypatch):
        import threading

        started, resume, idle = threading.Event(), threading.Event(), threading.Event()

        def download(*args, **kwargs):
            started.set()
            assert resume.wait(10)

        def install():
            core.wait_for_update()
            idle.set()

        core.remove_model("fake-asr-b")
        monkeypatch.setattr(core.store, "download", download)
        core.download_model("fake-asr-b")
        assert started.wait(5)
        threading.Thread(target=install, daemon=True).start()
        try:
            with core._changed:
                assert core._changed.wait_for(lambda: core.snapshot()["app"]["updating"], 5)
            assert not idle.is_set()
        finally:
            resume.set()
        assert idle.wait(5)

    @pytest.mark.skipif(sys.platform != "darwin", reason="Sparkle is for macOS")
    def test_the_restart_waits_for_running_work(self, monkeypatch):
        import threading

        from PyObjCTools import AppHelper

        from speech_app import updates

        monkeypatch.setattr(AppHelper, "callAfter", lambda function, *args: function(*args))
        monkeypatch.setattr(updates.time, "sleep", lambda seconds: threading.Event().wait(0.01))
        delegate = updates._delegate_class().alloc().init()
        postpone = delegate.updater_shouldPostponeRelaunchForUpdate_untilInvokingBlock_
        busy, installed = threading.Event(), threading.Event()
        delegate.busy = busy.is_set
        assert not postpone(None, None, installed.set)
        busy.set()
        assert postpone(None, None, installed.set)
        assert not installed.wait(0.1)
        busy.clear()
        assert installed.wait(5)


class TestServer:
    @pytest.fixture
    def server(self, core):
        from speech_app.server import Server

        running = Server(core)
        running.start()
        yield running
        running.stop()

    def request(self, server, method, path, body=None, cookie=True, host=None, headers=None):
        connection = http.client.HTTPConnection("127.0.0.1", server.port, timeout=10)
        send = {"Host": host or f"127.0.0.1:{server.port}", **(headers or {})}
        if cookie:
            send["Cookie"] = f"speech_app_session={server.key}"
        payload = json.dumps(body).encode() if body is not None else None
        if payload:
            send["Content-Type"] = "application/json"
        connection.request(method, path, body=payload, headers=send)
        response = connection.getresponse()
        data = response.read()
        connection.close()
        return response, data

    def test_only_the_window_gets_in(self, server):
        assert self.request(server, "GET", "/api/state", cookie=False)[0].status == 403
        assert self.request(server, "GET", "/", cookie=False)[0].status == 403
        assert self.request(server, "GET", "/?k=wrong", cookie=False)[0].status == 403
        response, _ = self.request(server, "GET", f"/?k={server.key}", cookie=False)
        assert response.status == 302 and response.getheader("Location") == "/"
        cookie = response.getheader("Set-Cookie")
        assert server.key in cookie and "HttpOnly" in cookie and "SameSite=Strict" in cookie
        # a web page reaching the server through its own host name is refused
        assert self.request(server, "GET", "/api/state", host="evil.example:80")[0].status == 403

    def test_interface_files(self, server):
        response, data = self.request(server, "GET", "/")
        assert response.status == 200 and b"<title>" in data
        assert "text/html" in response.getheader("Content-Type")
        assert self.request(server, "GET", "/app.js")[0].status == 200
        assert self.request(server, "GET", "/app.css")[0].status == 200
        for path in ("/../core.py", "/..%2Fcore.py", "/missing.js"):
            assert self.request(server, "GET", path)[0].status == 404
        assert b"http://" not in data.replace(b"http://www.w3.org", b"")  # nothing loaded from the internet

    def test_check_for_updates(self, server, core):
        core.updater = TestUpdates.Updater()
        response, _ = self.request(server, "POST", "/api/updates/check")
        assert response.status == 200 and core.updater.checks == 1

    def test_a_job_through_the_api(self, server, core, wav):
        assert self.request(server, "POST", "/api/staged", {"paths": [str(wav)]})[0].status == 200
        response, data = self.request(server, "POST", "/api/start", {**OPTIONS, "mode": "nonsense"})
        assert response.status == 400 and "Choose what you need" in json.loads(data)["error"]
        response, data = self.request(server, "POST", "/api/start", OPTIONS)
        assert json.loads(data) == {"started": 1}
        job = wait_for(core)

        _, data = self.request(server, "GET", "/api/state")
        state = json.loads(data)
        assert state["jobs"][0]["status"] == "done" and state["app"]["native_dialogs"] is False
        assert {m["id"] for m in state["models"]} >= {"whisper-tiny", "fake-asr", "nemotron-3-diarization"}

        _, data = self.request(server, "GET", f"/api/jobs/{job['id']}/export?format=txt")
        assert json.loads(data)["text"] == "Speaker 1: Hello there.\nSpeaker 2: How are you?\n"
        _, data = self.request(server, "POST", f"/api/jobs/{job['id']}/speaker", {"old": "Speaker 1", "new": "Ada"})
        assert json.loads(data)["result"]["speakers"] == ["Ada", "Speaker 2"]

        # the saved audio can be played from any position
        response, data = self.request(server, "GET", f"/api/jobs/{job['id']}/audio", headers={"Range": "bytes=100-199"})
        assert response.status == 206 and len(data) == 100
        assert response.getheader("Content-Range").startswith("bytes 100-199/")
        response, data = self.request(server, "GET", f"/api/jobs/{job['id']}/audio")
        assert response.status == 200 and response.getheader("Content-Type") == "audio/mp4"

        assert self.request(server, "DELETE", f"/api/jobs/{job['id']}")[0].status == 200
        assert self.request(server, "GET", f"/api/jobs/{job['id']}/result")[0].status == 400
        assert self.request(server, "GET", "/api/nope")[0].status == 404

    def test_the_nvidia_add_on_where_there_is_none(self, server):
        _, data = self.request(server, "GET", "/api/state")
        assert json.loads(data)["nvidia"] is None
        response, data = self.request(server, "POST", "/api/nvidia/install")
        assert response.status == 400 and "cannot be installed" in json.loads(data)["error"]
        assert self.request(server, "POST", "/api/nvidia/dismiss")[0].status == 200
        response, data = self.request(server, "POST", "/api/restart")
        assert response.status == 400 and "open it again" in json.loads(data)["error"]

    def test_upload_for_browser_use(self, server, core, wav):
        connection = http.client.HTTPConnection("127.0.0.1", server.port, timeout=10)
        connection.request(
            "POST", "/api/upload?name=..%2F..%2Fmy%20talk.wav", body=wav.read_bytes(),
            headers={"Cookie": f"speech_app_session={server.key}"},
        )
        assert connection.getresponse().status == 200
        connection.close()
        staged = core.snapshot()["staged"][0]
        assert staged["name"] == "my talk.wav" and staged["uploaded"] and not staged["error"]
        from speech_app import paths

        assert paths.uploads_dir() in __import__("pathlib").Path(staged["path"]).parents
        core.unstage(staged["id"])
        assert list(paths.uploads_dir().iterdir()) == []  # the copy is removed with it

    def test_waiting_for_changes(self, server, core):
        import threading

        _, data = self.request(server, "GET", "/api/state")
        state = json.loads(data)
        assert state["settings"]["auto_save"] is False
        update = threading.Timer(0.2, lambda: core.update_settings({"auto_save": True}))
        deadline = time.monotonic() + 5
        update.start()
        try:
            # Device detection can wake the poll first. Follow each revision like the UI.
            while not state["settings"]["auto_save"] and time.monotonic() < deadline:
                revision = state["rev"]
                _, data = self.request(server, "GET", f"/api/state?since={revision}")
                state = json.loads(data)
                assert state["rev"] > revision
            assert state["settings"]["auto_save"] is True
        finally:
            update.join()


def test_install_helper_marks_a_model(fakes):
    assert install(fakes, "fake-asr").is_dir()
