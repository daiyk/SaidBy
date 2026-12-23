"""Tests for the configuration, the result models and the pipeline itself.

The pipeline runs with stand-in models (see conftest.py), so these tests show
that it works the same whichever models are plugged in.
"""

import json

import pytest

from speech_pipeline import catalog
from speech_pipeline.config import Config
from speech_pipeline.engines.base import Cancelled
from speech_pipeline.models import SpeakerSegment, TranscriptionResult
from speech_pipeline.store import ModelNotInstalled, ModelStore

from .conftest import FakeDiarizer, FakeTranscriber, fake_config


class TestConfig:
    def test_default_config(self):
        config = Config()
        assert config.mode == "diarize"
        assert config.asr_model == "whisper-large-v3"
        assert config.diarization_model == "pyannote-community-1"
        assert config.output_format is None
        assert config.effective_output_format() == "srt"
        assert config.speaker_labels == "Speaker"
        config.validate()  # no token needed: models are local

    def test_old_attribute_names_still_work(self):
        config = Config()
        config.whisper_model = "base"
        config.pyannote_model = "nvidia/Nemotron-3-Diarization"
        assert config.asr_spec.id == "whisper-base"
        assert config.diarization_spec.id == "nemotron-3-diarization"

    def test_invalid_models(self):
        with pytest.raises(ValueError, match="Unknown speech model"):
            Config(asr_model="invalid_model").validate()
        with pytest.raises(ValueError, match="Unknown speaker model"):
            Config(diarization_model="whisper-tiny").validate()
        # the speaker model is not looked at unless speakers are asked for
        Config(mode="timestamps", diarization_model="nonsense").validate()

    def test_language_must_be_one_the_model_knows(self):
        Config(mode="transcribe", asr_model="cohere-transcribe-2", language="de").validate()
        with pytest.raises(ValueError, match="does not support the language 'sv'"):
            Config(mode="transcribe", asr_model="cohere-transcribe-2", language="sv").validate()
        Config(mode="transcribe", asr_model="whisper-tiny", language="sv").validate()

    def test_speaker_counts(self):
        with pytest.raises(ValueError, match="cannot be larger"):
            Config(min_speakers=4, max_speakers=2).validate()
        with pytest.raises(ValueError, match="at least 1"):
            Config(max_speakers=0).validate()

    def test_mode_default_output_formats(self):
        assert Config(mode="transcribe").effective_output_format() == "txt"
        assert Config(mode="timestamps").effective_output_format() == "srt"
        assert Config(mode="diarize").effective_output_format() == "srt"

    def test_invalid_mode(self):
        with pytest.raises(ValueError, match="Invalid pipeline mode"):
            Config(mode="everything").validate()

    def test_transcribe_rejects_subtitle_formats(self):
        with pytest.raises(ValueError, match="Invalid output format 'srt' for mode 'transcribe'"):
            Config(mode="transcribe", output_format="srt").validate()

    def test_from_env(self, monkeypatch, tmp_path):
        env_file = tmp_path / ".env"
        env_file.write_text(
            "PIPELINE_MODE=Timestamps\nOUTPUT_FORMAT=\nMIN_SPEAKERS=\n"
            "WHISPER_MODEL=large-v3-turbo\nPYANNOTE_MODEL=pyannote/speaker-diarization-3.1\n"
            "SPEECH_LANGUAGE=DE\nWHISPER_APPLE_GPU=1\n"
        )
        for key in ("PIPELINE_MODE", "OUTPUT_FORMAT", "MIN_SPEAKERS", "HUGGINGFACE_TOKEN",
                    "ASR_MODEL", "WHISPER_MODEL", "DIARIZATION_MODEL", "PYANNOTE_MODEL",
                    "SPEECH_LANGUAGE", "WHISPER_APPLE_GPU"):
            monkeypatch.delenv(key, raising=False)
        config = Config.from_env(str(env_file))
        assert config.mode == "timestamps"
        assert config.output_format is None and config.min_speakers is None
        assert config.asr_spec.id == "whisper-large-v3-turbo"  # the old variable and name
        assert config.diarization_model == "pyannote-community-1"  # 3.1 is replaced
        assert config.language == "de"
        assert config.engine_options == {"apple_gpu": True}
        config.validate()


class TestResults:
    @pytest.fixture
    def sample_result(self):
        segments = [
            SpeakerSegment(0.0, 2.0, "Speaker 1", "Hello there", 0.9),
            SpeakerSegment(2.0, 4.0, "Speaker 2", "How are you?", 0.85),
            SpeakerSegment(4.0, 6.0, "Speaker 1", "I'm doing well", 0.92),
        ]
        return TranscriptionResult(segments, 6.0, ["Speaker 1", "Speaker 2"], language="en")

    def test_segment(self):
        segment = SpeakerSegment(1.0, 3.0, "Speaker A", "Test text", 0.8)
        assert segment.duration == 2.0
        assert segment.to_dict() == {
            "start": 1.0, "end": 3.0, "speaker": "Speaker A",
            "text": "Test text", "confidence": 0.8, "duration": 2.0,
        }

    def test_to_srt(self, sample_result):
        srt = sample_result.to_srt()
        assert "1\n00:00:00,000 --> 00:00:02,000\nSpeaker 1: Hello there" in srt
        assert "Speaker 2: How are you?" in srt

    def test_to_vtt(self, sample_result):
        vtt = sample_result.to_vtt()
        assert vtt.startswith("WEBVTT")
        assert "00:00:00.000 --> 00:00:02.000\nSpeaker 1: Hello there" in vtt

    def test_research_software_formats(self, sample_result):
        sample_result.segments[1].start = 3661.96
        sample_result.segments[1].end = 3663.0
        sample_result.segments[1].text = "How\tare\nyou?"
        assert sample_result.to_qda().startswith(
            "[00:00:00] Speaker 1: Hello there\n\n[01:01:01] Speaker 2: "
        )
        lines = sample_result.to_nvivo().splitlines()
        assert lines[0] == "00:00:00.0-00:00:02.0\tSpeaker 1\tHello there"
        assert lines[1] == "01:01:02.0-01:01:03.0\tSpeaker 2\tHow are you?"
        assert {line.count("\t") for line in lines} == {2}  # NVivo refuses uneven lines

    def test_research_formats_without_speakers(self):
        result = TranscriptionResult([SpeakerSegment(1.5, 2.0, None, "Hi.")], 3.0, [])
        assert result.to_qda() == "[00:00:01] Hi.\n"
        assert result.to_nvivo() == "00:00:01.5-00:00:02.0\tHi.\n"

    def test_to_json_keeps_text_readable(self, sample_result):
        sample_result.segments[0].text = "你好"
        text = sample_result.to_json()
        data = json.loads(text)
        assert data["total_duration"] == 6.0 and data["language"] == "en"
        assert len(data["speakers"]) == 2 and len(data["segments"]) == 3
        assert "你好" in text

    def test_to_txt(self, sample_result):
        assert sample_result.to_txt() == (
            "Speaker 1: Hello there\nSpeaker 2: How are you?\nSpeaker 1: I'm doing well\n"
        )

    def test_outputs_without_speakers(self):
        result = TranscriptionResult(
            [SpeakerSegment(0.0, 1.5, None, "Hello there"), SpeakerSegment(1.5, 3.0, None, "How are you?")],
            3.0,
            [],
        )
        assert result.to_txt() == "Hello there\nHow are you?\n"
        srt = result.to_srt()
        assert "00:00:00,000 --> 00:00:01,500\nHello there" in srt
        assert "None" not in srt and ":" not in srt.split("\n")[2]
        assert "00:00:01.500 --> 00:00:03.000\nHow are you?" in result.to_vtt()
        assert result.get_speaker_stats() == {}

    def test_speaker_stats(self, sample_result):
        stats = sample_result.get_speaker_stats()
        assert stats["Speaker 1"]["total_time"] == 4.0
        assert abs(stats["Speaker 1"]["percentage"] - 66.67) < 0.1
        assert stats["Speaker 1"]["segments_count"] == 2
        assert stats["Speaker 2"]["total_time"] == 2.0


class TestPipeline:
    def test_full_pipeline_with_speakers(self, pipeline_factory, wav, tmp_path):
        pipeline = pipeline_factory("diarize")
        stages = []
        result = pipeline.process(
            wav,
            min_speakers=2,
            max_speakers=3,
            output_path=str(tmp_path / "out"),
            on_progress=lambda stage, fraction: stages.append(stage),
        )
        assert [(s.speaker, s.text) for s in result.segments] == [
            ("Speaker 1", "Hello there."),
            ("Speaker 2", "How are you?"),
        ]
        assert result.speakers == ["Speaker 1", "Speaker 2"]
        assert result.total_duration == pytest.approx(3.0, abs=0.01)
        assert (result.language, result.language_probability) == ("en", 0.99)
        assert "Speaker 1: Hello there." in (tmp_path / "out.srt").read_text()

        transcriber, diarizer = FakeTranscriber.instances[-1], FakeDiarizer.instances[-1]
        assert transcriber.calls == [{"seconds": pytest.approx(3.0, abs=0.01), "language": None, "times": "word"}]
        assert diarizer.calls == [{"min": 2, "max": 3}]
        # stages arrive in order, each one once it has started
        assert list(dict.fromkeys(stages)) == ["decode", "diarize", "transcribe", "finish"]

    @pytest.mark.parametrize(
        "mode,times,suffix,expected",
        [
            ("transcribe", "none", ".txt", "Hello there.\nHow are you?\n"),
            ("timestamps", "segment", ".srt", "00:00:00,100 --> 00:00:00,900\nHello there."),
        ],
    )
    def test_modes_without_speakers(self, pipeline_factory, wav, tmp_path, mode, times, suffix, expected):
        pipeline = pipeline_factory(mode)
        result = pipeline.process(wav, min_speakers=2, output_path=str(tmp_path / "out"))
        assert pipeline.diarizer is None and FakeDiarizer.instances == []
        assert pipeline.get_model_info()["diarization_model"] is None
        assert FakeTranscriber.instances[-1].calls[0]["times"] == times
        assert result.speakers == [] and [s.speaker for s in result.segments] == [None, None]
        assert expected in (tmp_path / "out").with_suffix(suffix).read_text()

    def test_clip_keeps_the_original_timeline(self, pipeline_factory, wav, tmp_path):
        pipeline = pipeline_factory("timestamps")
        result = pipeline.process(
            wav, output_path=str(tmp_path / "out"), output_format="srt", start=1.0, duration=1.25
        )
        assert FakeTranscriber.instances[-1].calls[0]["seconds"] == pytest.approx(1.25)
        assert result.total_duration == pytest.approx(1.25)
        assert [(s.start, s.end) for s in result.segments] == [
            (pytest.approx(1.1), pytest.approx(1.9)),
            (pytest.approx(2.1), pytest.approx(3.3)),
        ]
        assert "00:00:01,100 --> 00:00:01,900" in (tmp_path / "out.srt").read_text()

    def test_video_and_language(self, pipeline_factory, video):
        pipeline = pipeline_factory("timestamps")
        result = pipeline.process(video, language="de")
        assert FakeTranscriber.instances[-1].calls[0] == {
            "seconds": pytest.approx(3.0, abs=0.11), "language": "de", "times": "segment",
        }
        assert result.language == "de"

    @pytest.mark.parametrize("fmt,expected", [
        ("txt", "[1.00-2.00] SPEAKER_00\n[2.00-4.00] SPEAKER_01\n"),
        ("rttm", "SPEAKER in 1 1.000 1.000 <NA> <NA> SPEAKER_00 <NA> <NA>\n"),
    ])
    def test_speaker_turns_can_be_saved(self, pipeline_factory, wav, tmp_path, fmt, expected):
        pipeline = pipeline_factory("diarize")
        pipeline.process(
            wav, start=1.0,
            diarization_output_path=str(tmp_path / "turns"), diarization_output_format=fmt,
        )
        assert expected in (tmp_path / f"turns.{fmt}").read_text()

    def test_speaker_turns_default_location(self, pipeline_factory, wav):
        pipeline_factory("diarize").process(wav, diarization_output_path=None)
        assert (wav.parent / "in_diarization.txt").is_file()

    def test_cancel(self, pipeline_factory, wav):
        pipeline = pipeline_factory("diarize")
        with pytest.raises(Cancelled):
            pipeline.process(wav, cancelled=lambda: True)

    def test_models_are_swapped_only_when_they_change(self, pipeline_factory):
        pipeline = pipeline_factory("diarize")
        first_asr, first_diarizer = pipeline.transcriber, pipeline.diarizer
        assert first_asr.spec.id == "fake-asr" and first_diarizer.spec.id == "fake-diar"

        pipeline.configure(mode="timestamps")  # the speaker model is released
        assert pipeline.transcriber is first_asr and pipeline.diarizer is None

        pipeline.configure(asr_model="fake-asr-b", mode="diarize")
        assert pipeline.transcriber is not first_asr and not first_asr.loaded
        assert pipeline.transcriber.spec.id == "fake-asr-b"
        assert pipeline.diarizer is not None and pipeline.diarizer is not first_diarizer

        same = pipeline.transcriber
        pipeline.configure(asr_model="fake-asr-b")
        assert pipeline.transcriber is same

    def test_engine_options_reach_the_engine(self, fakes, pipeline_factory):
        pipeline = pipeline_factory(config=fake_config("transcribe", engine_options={"apple_gpu": True}))
        assert pipeline.transcriber.options == {"apple_gpu": True}
        first = pipeline.transcriber
        pipeline.config.engine_options = {}
        pipeline.configure()
        assert pipeline.transcriber is not first and pipeline.transcriber.options == {}

    def test_loading_can_be_deferred(self, pipeline_factory):
        pipeline = pipeline_factory("transcribe", load=False)
        assert pipeline.transcriber is None
        stages = []
        pipeline.load(lambda stage, fraction: stages.append((stage, fraction)))
        assert pipeline.transcriber is not None
        assert stages == [("load", 0.0), ("load", 1.0)]

    def test_a_missing_model_says_how_to_get_it(self, fakes, tmp_path):
        from speech_pipeline.pipeline import SpeechPipeline

        empty = ModelStore(models_dir=tmp_path / "none", bundled_dirs=[], use_hf_cache=False)
        with pytest.raises(ModelNotInstalled, match="speech-pipeline models download fake-asr"):
            SpeechPipeline(config=fake_config("transcribe"), device="cpu", store=empty)

    def test_unknown_device(self, fakes):
        from speech_pipeline.pipeline import SpeechPipeline

        with pytest.raises(ValueError, match="Unsupported device"):
            SpeechPipeline(config=fake_config("transcribe"), device="quantum", store=fakes)

    def test_model_info(self, pipeline_factory):
        info = pipeline_factory("diarize").get_model_info()
        assert info == {
            "mode": "diarize", "asr_model": "fake-asr", "diarization_model": "fake-diar",
            "device": "cpu", "sample_rate": 16000,
        }
        assert catalog.get("fake-asr").kind == catalog.ASR
