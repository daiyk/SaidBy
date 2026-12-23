"""Shared fixtures: tiny media files made with PyAV, and stand-in models.

Nothing here needs the internet, a downloaded model or an installed FFmpeg.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import List, Optional

import av
import numpy as np
import pytest

from speech_pipeline import catalog, engines
from speech_pipeline.devices import available_devices
from speech_pipeline.engines.base import (
    Diarization,
    Diarizer,
    RunContext,
    Segment,
    Transcriber,
    Transcript,
    Turn,
    Word,
)
from speech_pipeline.store import MARKER, ModelStore


@pytest.fixture(autouse=True)
def no_intel_graphics(request, monkeypatch):
    """The graphics of this computer must not change the tests, nor slow them down."""
    if request.module.__name__.rpartition(".")[2] != "test_intel":
        monkeypatch.setattr("speech_pipeline.intel.find", lambda: None)
    available_devices.cache_clear()
    yield
    available_devices.cache_clear()


def write_media(
    path: Path,
    *,
    audio_seconds: float = 1.0,
    audio_delay: float = 0.0,
    video_seconds: float = 0.0,
    silent_tracks_first: int = 0,
    audio_codec: str = "pcm_s16le",
    video_codec: str = "mpeg4",
    rate: int = 48000,
    with_audio: bool = True,
) -> Path:
    """Write a test file: an optional black video and one or more sine tracks."""
    with av.open(str(path), "w") as out:
        video = None
        if video_seconds:
            video = out.add_stream(video_codec, rate=10)
            context = video.codec_context
            context.width, context.height, context.pix_fmt = 32, 32, "yuv420p"
        tracks = []
        if with_audio:
            for _ in range(silent_tracks_first + 1):
                track = out.add_stream(audio_codec, rate=rate, layout="mono")
                if audio_codec == "wmav2":
                    track.codec_context.bit_rate = 128000  # it has no usable default
                tracks.append(track)

        if video is not None:
            for index in range(int(video_seconds * 10)):
                frame = av.VideoFrame.from_ndarray(np.zeros((32, 32, 3), np.uint8), format="rgb24")
                frame.pts = index
                for packet in video.encode(frame):
                    out.mux(packet)
            for packet in video.encode(None):
                out.mux(packet)

        count = int(audio_seconds * rate)
        tone = (0.5 * np.sin(2 * np.pi * 440 * np.arange(count) / rate)).astype(np.float32)
        for index, stream in enumerate(tracks):
            samples = np.zeros_like(tone) if index < silent_tracks_first else tone
            source = av.AudioFrame.from_ndarray(samples[None, :], format="fltp", layout="mono")
            source.sample_rate = rate
            context = stream.codec_context
            convert = av.AudioResampler(format=context.format.name, layout="mono", rate=rate)
            fifo = av.AudioFifo()
            for converted in convert.resample(source):
                fifo.write(converted)
            position = int(audio_delay * rate)
            size = context.frame_size or 1024
            while fifo.samples:
                chunk = fifo.read(min(size, fifo.samples))
                chunk.pts = position
                position += chunk.samples
                for packet in stream.encode(chunk):
                    out.mux(packet)
            for packet in stream.encode(None):
                out.mux(packet)
    return path


@pytest.fixture
def wav(tmp_path) -> Path:
    """Three seconds of tone at 16 kHz."""
    return write_media(tmp_path / "in.wav", audio_seconds=3.0, rate=16000)


@pytest.fixture
def video(tmp_path) -> Path:
    """A 3 s video whose 1 s of sound starts at 1 s. The name has spaces and accents."""
    return write_media(
        tmp_path / "meeting ünicode space.MKV",
        audio_seconds=1.0,
        audio_delay=1.0,
        video_seconds=3.0,
    )


WORDS = [
    Word(0.1, 0.5, " Hello", 0.9),
    Word(0.5, 0.9, " there.", 0.9),
    Word(1.1, 1.5, " How", 0.8),
    Word(1.5, 1.9, " are", 0.8),
    Word(1.9, 2.3, " you?", 0.8),
]


class FakeTranscriber(Transcriber):
    """Returns two fixed sentences and records how it was called."""

    instances: List["FakeTranscriber"] = []

    def load(self) -> None:
        self.loaded = True
        self.calls: List[dict] = []
        type(self).instances.append(self)

    def close(self) -> None:
        self.loaded = False

    def transcribe(self, audio, *, language=None, times="segment", ctx=None) -> Transcript:
        ctx = ctx or RunContext()
        ctx.check()
        ctx.report(0.5)
        self.calls.append({"seconds": audio.duration, "language": language, "times": times})
        timed = times == "word"
        return Transcript(
            [
                Segment(0.1, 0.9, "Hello there.", WORDS[:2] if timed else [], 0.9),
                Segment(1.1, 2.3, "How are you?", WORDS[2:] if timed else [], 0.8),
            ],
            language=language or "en",
            language_probability=0.99,
        )


class FakeDiarizer(Diarizer):
    instances: List["FakeDiarizer"] = []

    def load(self) -> None:
        self.calls: List[dict] = []
        type(self).instances.append(self)

    def diarize(self, audio, *, min_speakers=None, max_speakers=None, ctx=None) -> Diarization:
        ctx = ctx or RunContext()
        ctx.check()
        self.calls.append({"min": min_speakers, "max": max_speakers})
        return Diarization([Turn(0.0, 1.0, "SPEAKER_00"), Turn(1.0, 3.0, "SPEAKER_01")])


def _spec(model_id: str, kind: str, engine: str, **extra) -> catalog.ModelSpec:
    return catalog.ModelSpec(
        id=model_id,
        kind=kind,
        engine=engine,
        name=model_id.replace("-", " ").title(),
        repo=f"test/{model_id}",
        size_bytes=1000,
        summary="A stand-in for tests.",
        license="MIT",
        license_url="https://example.invalid/licence",
        required=("weights.bin",),
        **extra,
    )


def install(store: ModelStore, model_id: str) -> Path:
    """Put a stand-in model where the store looks for downloads."""
    folder = store.models_dir / model_id
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "weights.bin").write_bytes(b"0")
    (folder / MARKER).write_text(json.dumps({"id": model_id}))
    return folder


@pytest.fixture
def fakes(monkeypatch, tmp_path) -> ModelStore:
    """Stand-in models in the catalogue, installed in a temporary store."""
    FakeTranscriber.instances.clear()
    FakeDiarizer.instances.clear()
    monkeypatch.setitem(engines._registry, "fake-asr", FakeTranscriber)
    monkeypatch.setitem(engines._registry, "fake-diar", FakeDiarizer)
    specs = [
        _spec("fake-asr", catalog.ASR, "fake-asr"),
        _spec("fake-asr-b", catalog.ASR, "fake-asr", languages=("en", "de")),
        _spec("fake-diar", catalog.DIARIZATION, "fake-diar", speaker_hints=True),
    ]
    for spec in specs:
        monkeypatch.setitem(catalog._models, spec.id, spec)
    store = ModelStore(models_dir=tmp_path / "models", bundled_dirs=[], use_hf_cache=False)
    for spec in specs:
        install(store, spec.id)
    return store


def fake_config(mode: str = "diarize", **changes):
    from speech_pipeline.config import Config

    return Config(mode=mode, asr_model="fake-asr", diarization_model="fake-diar", **changes)


@pytest.fixture
def pipeline_factory(fakes):
    from speech_pipeline.pipeline import SpeechPipeline

    def make(mode: str = "diarize", config: Optional[object] = None, **kwargs):
        return SpeechPipeline(
            config=config or fake_config(mode), device="cpu", store=fakes, **kwargs
        )

    return make
