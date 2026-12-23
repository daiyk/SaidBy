"""Where models are found, how they are downloaded, and the offline guarantees."""

import json
import os
import subprocess
import sys
import threading

import pytest

from speech_pipeline import catalog, privacy
from speech_pipeline import store as store_module
from speech_pipeline.store import (
    MARKER,
    DownloadCancelled,
    DownloadError,
    ModelStore,
    store_summary,
)


def fake_worker(monkeypatch, body: str) -> None:
    """Replace the download worker by a small script. It gets the target folder
    as ``sys.argv[2]`` and talks the worker's line protocol."""
    script = "import json, os, sys, time\ntarget = sys.argv[2]\n" + body
    monkeypatch.setattr(
        store_module,
        "worker_command",
        lambda model_id, target: [sys.executable, "-c", script, model_id, str(target)],
    )


class TestLookup:
    def test_downloaded_model(self, fakes):
        spec = catalog.get("fake-asr")
        found = fakes.find(spec)
        assert found.source == "downloaded" and found.removable
        assert fakes.require(spec) == fakes.models_dir / "fake-asr"
        assert fakes.size_on_disk(spec) > 0

    def test_a_half_finished_download_does_not_count(self, fakes):
        spec = catalog.get("fake-asr")
        (fakes.models_dir / "fake-asr" / MARKER).unlink()
        assert fakes.find(spec) is None
        with pytest.raises(store_module.ModelNotInstalled):
            fakes.require(spec)

    def test_bundled_models_come_first_and_cannot_be_removed(self, fakes, tmp_path):
        bundle = tmp_path / "bundle" / "fake-asr"
        bundle.mkdir(parents=True)
        (bundle / "weights.bin").write_bytes(b"0")
        store = ModelStore(fakes.models_dir, bundled_dirs=[tmp_path / "bundle"], use_hf_cache=False)
        found = store.find(catalog.get("fake-asr"))
        assert (found.source, found.path, found.removable) == ("bundled", bundle, False)

    def test_models_in_the_hugging_face_cache_are_reused(self, fakes, tmp_path, monkeypatch):
        snapshot = tmp_path / "cache" / "models--test--fake-asr" / "snapshots" / "abc123"
        snapshot.mkdir(parents=True)
        (snapshot / "weights.bin").write_bytes(b"0")
        monkeypatch.setenv("HF_HUB_CACHE", str(tmp_path / "cache"))
        empty = tmp_path / "empty"
        found = ModelStore(empty, bundled_dirs=[]).find(catalog.get("fake-asr"))
        assert (found.source, found.path, found.removable) == ("cache", snapshot, False)
        assert ModelStore(empty, bundled_dirs=[], use_hf_cache=False).find(catalog.get("fake-asr")) is None

    def test_remove_only_touches_downloads(self, fakes):
        spec = catalog.get("fake-asr")
        fakes.remove(spec)
        assert fakes.find(spec) is None and not (fakes.models_dir / "fake-asr").exists()
        fakes.remove(spec)  # removing twice is harmless

    def test_summary_lists_every_model_with_its_state(self, fakes):
        rows = {row["id"]: row for row in store_summary(fakes)}
        assert rows["fake-asr"]["installed"] and rows["fake-asr"]["source"] == "downloaded"
        assert not rows["whisper-tiny"]["installed"] and rows["whisper-tiny"]["path"] is None
        assert rows["pyannote-community-1"]["gated"] and rows["nemotron-3-diarization"]["max_speakers"] == 8
        json.dumps(rows)  # plain data, ready for the interface


class TestDownload:
    def test_download_reports_progress_and_marks_the_model(self, fakes, monkeypatch):
        spec = catalog.get("fake-asr")
        fakes.remove(spec)
        fake_worker(monkeypatch, """
print(json.dumps({"event": "progress", "done": 5, "total": 10}), flush=True)
open(os.path.join(target, "weights.bin"), "wb").write(b"0123456789")
print(json.dumps({"event": "progress", "done": 10, "total": 10}), flush=True)
print(json.dumps({"event": "done"}), flush=True)
assert os.environ.get("SPEECH_PIPELINE_ONLINE") == "1" and "HF_HUB_OFFLINE" not in os.environ
assert os.environ.get("HF_TOKEN") == "secret"
""")
        seen = []
        path = fakes.download(spec, token="secret", progress=lambda done, total: seen.append((done, total)))
        assert seen == [(5, 10), (10, 10)]
        assert path == fakes.models_dir / "fake-asr" and fakes.find(spec).source == "downloaded"

    def test_no_token_is_passed_unless_given(self, fakes, monkeypatch):
        spec = catalog.get("fake-asr")
        monkeypatch.setenv("HF_TOKEN", "from-the-machine")
        fake_worker(monkeypatch, """
assert "HF_TOKEN" not in os.environ
open(os.path.join(target, "weights.bin"), "wb").write(b"0")
""")
        fakes.download(spec)

    @pytest.mark.parametrize(
        "message,expected",
        [
            ("GatedRepoError: 401 Client Error", "Accept the model's terms at https://huggingface.co/test/fake-asr"),
            ("ConnectionError: Failed to resolve host", "Check the internet connection"),
            ("OSError: [Errno 28] No space left on device", "Not enough disk space"),
            ("ValueError: odd", "Downloading Fake Asr failed: ValueError: odd"),
        ],
    )
    def test_errors_are_explained(self, fakes, monkeypatch, message, expected):
        spec = catalog.get("fake-asr")
        fakes.remove(spec)
        fake_worker(monkeypatch, f"print(json.dumps({{'event': 'error', 'message': {message!r}}})); sys.exit(1)")
        with pytest.raises(DownloadError, match=expected):
            fakes.download(spec)
        assert fakes.find(spec) is None

    def test_the_worker_stops_when_the_app_is_gone(self):
        code = (
            "import threading, time\n"
            "from speech_pipeline import download\n"
            "def report():\n"
            "    while True:\n"
            "        download._emit(event='progress')\n"
            "        time.sleep(0.05)\n"
            "threading.Thread(target=report, daemon=True).start()\n"
            "time.sleep(60)  # the download itself\n"
        )
        worker = subprocess.Popen([sys.executable, "-c", code], stdout=subprocess.PIPE)
        assert json.loads(worker.stdout.readline()) == {"event": "progress"}
        worker.stdout.close()  # what the system does when the app ends, however it ends
        assert worker.wait(timeout=20) == 1

    def test_a_download_with_missing_files_is_not_accepted(self, fakes, monkeypatch):
        spec = catalog.get("fake-asr")
        fakes.remove(spec)
        fake_worker(monkeypatch, "print(json.dumps({'event': 'done'}))")
        with pytest.raises(DownloadError, match="files are missing"):
            fakes.download(spec)

    def test_cancel_stops_the_worker(self, fakes, monkeypatch):
        spec = catalog.get("fake-asr")
        fakes.remove(spec)
        fake_worker(monkeypatch, """
print(json.dumps({"event": "progress", "done": 1, "total": 10}), flush=True)
time.sleep(60)
""")
        cancel = threading.Event()
        with pytest.raises(DownloadCancelled):
            fakes.download(spec, progress=lambda done, total: cancel.set(), cancel=cancel)
        assert fakes.find(spec) is None

    def test_the_packaged_app_runs_the_worker_itself(self, monkeypatch, tmp_path):
        assert store_module.worker_command("whisper-tiny", tmp_path)[1:3] == ["-m", "speech_pipeline.download"]
        monkeypatch.setattr(sys, "frozen", True, raising=False)
        assert store_module.worker_command("whisper-tiny", tmp_path) == [
            sys.executable, "--download-worker", "whisper-tiny", str(tmp_path),
        ]

    def test_worker_rejects_bad_arguments(self, capsys):
        from speech_pipeline.download import main

        assert main([]) == 2
        assert json.loads(capsys.readouterr().out)["event"] == "error"


class TestPrivacy:
    SWITCHES = {
        "PYANNOTE_METRICS_ENABLED": "false",
        "ORT_DISABLE_TELEMETRY": "1",
        "OPENVINO_TELEMETRY_OPTOUT": "1",
        "HF_HUB_DISABLE_TELEMETRY": "1",
        "HF_HUB_OFFLINE": "1",
        "TRANSFORMERS_OFFLINE": "1",
    }

    def test_importing_the_package_switches_tracking_and_network_off(self):
        import speech_pipeline  # noqa: F401

        for name, value in self.SWITCHES.items():
            assert os.environ.get(name) == value, name

    def test_the_libraries_see_the_switches(self):
        code = (
            "import speech_pipeline, os\n"
            "import huggingface_hub.constants as c\n"
            "from pyannote.audio.telemetry.metrics import is_metrics_enabled\n"
            "print(c.HF_HUB_OFFLINE, c.HF_HUB_DISABLE_TELEMETRY, is_metrics_enabled())\n"
        )
        env = {k: v for k, v in os.environ.items() if k not in self.SWITCHES and k != privacy.ONLINE_FLAG}
        result = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, timeout=120)
        assert result.stdout.split() == ["True", "True", "False"], result.stderr[-2000:]

    def test_only_the_download_worker_goes_online(self):
        env = privacy.online_environment()
        assert env[privacy.ONLINE_FLAG] == "1"
        assert "HF_HUB_OFFLINE" not in env and "TRANSFORMERS_OFFLINE" not in env
        assert env["PYANNOTE_METRICS_ENABLED"] == "false" and env["ORT_DISABLE_TELEMETRY"] == "1"
        code = "import speech_pipeline, huggingface_hub.constants as c; print(c.HF_HUB_OFFLINE)"
        result = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, timeout=120)
        assert result.stdout.strip() == "False", result.stderr[-2000:]
        assert os.environ["HF_HUB_OFFLINE"] == "1"  # this process stays offline

    def test_onnxruntime_is_also_told_through_its_own_call(self):
        from unittest.mock import patch

        with patch("onnxruntime.disable_telemetry_events") as disable:
            privacy.silence_onnxruntime()
        disable.assert_called_once_with()

    def test_importing_the_package_loads_no_model_library(self):
        code = (
            "import sys, speech_pipeline, speech_app\n"
            "heavy = [m for m in ('torch', 'transformers', 'faster_whisper', 'pyannote', 'onnxruntime') if m in sys.modules]\n"
            "print(heavy)\n"
        )
        result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=120)
        assert result.stdout.strip() == "[]", result.stderr[-2000:]
