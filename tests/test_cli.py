"""The command line, driven with stand-in models."""

import os
import subprocess
import sys
from pathlib import Path

import pytest
from click.testing import CliRunner

from speech_pipeline import store as store_module
from speech_pipeline.batch import discover_inputs, output_names
from speech_pipeline.cli import cli

from .conftest import FakeTranscriber, write_media


@pytest.fixture
def run(fakes, monkeypatch, tmp_path):
    """Run a command with the stand-in models as the configured ones."""
    monkeypatch.setenv(store_module.MODELS_DIR_ENV, str(fakes.models_dir))
    monkeypatch.setenv("HF_HUB_CACHE", str(tmp_path / "no-cache"))
    monkeypatch.setenv("ASR_MODEL", "fake-asr")
    monkeypatch.setenv("DIARIZATION_MODEL", "fake-diar")
    for name in ("PIPELINE_MODE", "OUTPUT_FORMAT", "MIN_SPEAKERS", "MAX_SPEAKERS",
                 "SPEECH_LANGUAGE", "HUGGINGFACE_TOKEN", "SPEAKER_LABELS", "WHISPER_APPLE_GPU"):
        monkeypatch.setenv(name, "")
    runner = CliRunner()
    return lambda *args: runner.invoke(cli, [str(a) for a in args])


def test_models_lists_what_is_installed(run):
    result = run("models")
    assert result.exit_code == 0
    lines = {line.split()[0]: line for line in result.output.splitlines() if line.startswith("  ")}
    assert "installed" in lines["fake-asr"] and "installed" in lines["fake-diar"]
    assert "installed" not in lines["whisper-tiny"] and "78 MB" in lines["whisper-tiny"]
    assert "cohere-transcribe-2" in lines and "nemotron-3-diarization" in lines


@pytest.mark.parametrize("mode,extension", [("transcribe", ".txt"), ("timestamps", ".srt"), ("diarize", ".srt")])
def test_process_names_the_output_after_the_input(run, video, mode, extension):
    result = run("process", video, "--mode", mode, "--device", "cpu")
    assert result.exit_code == 0, result.output
    output = video.with_suffix(extension)
    assert "Hello there." in output.read_text()
    assert ("Speaker 1: " in output.read_text()) == (mode == "diarize")


def test_process_options_reach_the_models(run, wav, tmp_path):
    result = run(
        "process", wav, "--mode", "timestamps", "-w", "fake-asr-b", "--language", "DE",
        "--start", "1", "--duration", "1.5", "-f", "json", "-o", tmp_path / "result.txt",
        "--device", "cpu",
    )
    assert result.exit_code == 0, result.output
    assert (tmp_path / "result.json").is_file()  # the extension follows the format
    engine = FakeTranscriber.instances[-1]
    assert engine.spec.id == "fake-asr-b"
    assert engine.calls == [{"seconds": pytest.approx(1.5), "language": "de", "times": "segment"}]
    assert "Clip: 1s to 2.50s" in result.output


def test_research_format_gets_its_own_file(run, wav):
    result = run("process", wav, "-f", "maxqda", "--device", "cpu")
    assert result.exit_code == 0, result.output
    text = (wav.parent / "in_maxqda.txt").read_text()
    assert text.startswith("[00:00:00] Speaker 1: Hello there.")


def test_unreadable_media_fails_before_any_model_is_loaded(run, tmp_path):
    silent = write_media(tmp_path / "silent.mp4", video_seconds=1.0, with_audio=False)
    result = run("process", silent, "--mode", "timestamps")
    assert result.exit_code == 1
    assert FakeTranscriber.instances == []


def test_a_model_that_is_not_downloaded(run, wav):
    result = run("process", wav, "--mode", "transcribe", "-w", "whisper-tiny", "--device", "cpu")
    assert result.exit_code == 1


def test_info(run, video, wav):
    result = run("info", video)
    assert result.exit_code == 0 and "Duration: 3." in result.output
    assert "Audio tracks: 1" in result.output
    assert "16000 Hz" in run("info", wav).output
    assert run("info", Path(__file__)).exit_code == 1


def test_batch_discovery_and_output_collisions(tmp_path):
    for name in ["b.wav", "A.MP4", "a.wav", "ignore.txt", "nested"]:
        (tmp_path / name).mkdir() if name == "nested" else (tmp_path / name).write_bytes(b"x")
    inputs = discover_inputs(tmp_path)
    assert [p.name for p in inputs] == ["A.MP4", "a.wav", "b.wav"]
    assert output_names(inputs, "srt") == ["A.MP4.srt", "a.wav.srt", "b.srt"]
    paths = [Path("a.wav.wav"), Path("a.mp4"), Path("a.wav")]
    assert output_names(paths, "srt") == ["a.wav.srt", "a.mp4.srt", "a.wav-2.srt"]


def test_batch_processes_a_folder(run, video, tmp_path):
    folder = tmp_path / "inputs"
    folder.mkdir()
    video.rename(folder / video.name)
    write_media(folder / "second.wav", audio_seconds=2.0, rate=16000)
    (folder / "notes.txt").write_text("not media")
    result = run("batch", folder, "--mode", "diarize", "--chunk-length", "60", "--device", "cpu")
    assert result.exit_code == 0, result.output
    assert "--chunk-length is ignored" in result.output
    outputs = sorted(p.name for p in (folder / "output" / "final_srt").iterdir())
    assert outputs == ["meeting ünicode space.srt", "second.srt"]
    # one model load for the whole folder
    assert len(FakeTranscriber.instances) == 1 and len(FakeTranscriber.instances[0].calls) == 2


def test_batch_without_media(run, tmp_path):
    result = run("batch", tmp_path)
    assert result.exit_code != 0 and "No supported audio/video files" in result.output


def test_download_and_remove(run, fakes):
    assert "already installed" in run("models", "download", "fake-asr").output
    result = run("models", "download", "pyannote-community-1")
    assert result.exit_code != 0 and "needs a Hugging Face access token" in result.output
    assert "Unknown model" in run("models", "download", "nope").output

    assert "Removed Fake Asr" in run("models", "remove", "fake-asr").output
    assert "is not installed" in run("models", "remove", "fake-asr").output


def test_output_to_a_file_with_an_old_code_page():
    """Redirected output on Windows cannot show the emoji and must not fail."""
    env = {**os.environ, "PYTHONIOENCODING": "cp1252", "PYTHONUTF8": "0"}
    result = subprocess.run(
        [sys.executable, "-m", "speech_pipeline.cli", "setup"], env=env, capture_output=True, timeout=120
    )
    assert result.returncode == 0, result.stderr[-2000:]
    assert b"Speech Pipeline Setup Guide" in result.stdout
