"""The engine interface, the adapters and the model-independent alignment."""

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import pytest

from speech_pipeline import catalog, engines
from speech_pipeline.align import TurnIndex, assign_speakers, without_speakers
from speech_pipeline.audio import Audio
from speech_pipeline.engines.base import (
    Cancelled,
    Diarization,
    RunContext,
    Segment,
    Turn,
    Word,
)
from speech_pipeline.engines.cohere_asr import attach_words
from speech_pipeline.textutil import join_text, words_to_segments

from .conftest import FakeTranscriber

AUDIO = Audio(np.zeros(16000 * 3, dtype=np.float32))


class TestCatalogue:
    def test_every_model_names_a_known_engine(self):
        for spec in catalog.all_models():
            assert issubclass(
                engines.engine_class(spec.engine),
                engines.Transcriber if spec.kind == catalog.ASR else engines.Diarizer,
            )
            assert spec.required, spec.id

    def test_whisper_repositories_match_faster_whisper(self):
        from faster_whisper.utils import _MODELS

        for spec in catalog.all_models(catalog.ASR):
            if spec.engine != "faster-whisper" or "turbo" in spec.id:
                continue
            assert _MODELS[spec.id.removeprefix("whisper-")] == spec.repo

    @pytest.mark.parametrize(
        "name,expected",
        [
            ("large-v3", "whisper-large-v3"),
            ("large", "whisper-large-v3"),
            ("turbo", "whisper-large-v3-turbo"),
            ("Whisper-Tiny", "whisper-tiny"),
            ("pyannote/speaker-diarization-community-1", "pyannote-community-1"),
            ("nvidia/Nemotron-3-Diarization", "nemotron-3-diarization"),
            ("CohereLabs/cohere-transcribe-2.0-nano", "cohere-transcribe-2-nano"),
        ],
    )
    def test_old_names_and_repositories_resolve(self, name, expected):
        assert catalog.get(name).id == expected

    def test_unknown_model_lists_the_valid_ones(self):
        with pytest.raises(ValueError, match="Unknown speech model: nope. Valid models: whisper-tiny"):
            catalog.get("nope", catalog.ASR)
        with pytest.raises(ValueError, match="Unknown speaker model"):
            catalog.get("whisper-tiny", catalog.DIARIZATION)

    def test_a_new_engine_is_one_registration(self, monkeypatch, tmp_path):
        monkeypatch.setitem(engines._registry, "mine", "tests.conftest:FakeTranscriber")
        spec = catalog.ModelSpec(
            id="mine", kind=catalog.ASR, engine="mine", name="Mine", repo="me/mine",
            size_bytes=1, summary="", license="MIT", license_url="",
            options={"flavour": "a"},
        )
        engine = engines.create(spec, tmp_path, "cpu", {"flavour": "b", "extra": 1})
        assert isinstance(engine, FakeTranscriber)
        assert engine.options == {"flavour": "b", "extra": 1}

    def test_unknown_engine(self):
        with pytest.raises(ValueError, match="Unknown engine 'nope'"):
            engines.engine_class("nope")


class TestText:
    def test_words_carry_their_own_spaces(self):
        assert join_text([" Hello", " world", "!"]) == "Hello world!"
        assert join_text(["你", "好", "。"]) == "你好。"

    def test_no_space_between_cjk_fragments(self):
        assert join_text([" 你好。", " 再见。"]) == "你好。再见。"
        assert join_text([" Hello.", " 你好。"]) == "Hello. 你好。"

    def test_words_become_sentences(self):
        words = [
            Word(0.0, 0.4, " One"), Word(0.4, 0.8, " two."),
            Word(1.0, 1.4, " Three"), Word(4.0, 4.4, " four"), Word(4.4, 4.8, " five."),
        ]
        segments = words_to_segments(words, max_gap=1.5)
        assert [s.text for s in segments] == ["One two.", "Three", "four five."]
        assert (segments[0].start, segments[0].end) == (0.0, 0.8)
        assert len(segments[2].words) == 2

    def test_long_runs_are_broken_up(self):
        words = [Word(float(i), i + 0.9, f" w{i}") for i in range(40)]
        segments = words_to_segments(words, max_seconds=15.0)
        assert len(segments) == 3
        assert all(s.end - s.start <= 15.0 for s in segments)


class TestAlignment:
    TURNS = [Turn(0.0, 1.0, "A"), Turn(1.0, 3.0, "B"), Turn(2.5, 2.8, "A")]

    def test_dominant_speaker(self):
        index = TurnIndex(self.TURNS)
        assert index.dominant(0.2, 0.6) == "A"
        assert index.dominant(0.8, 1.6) == "B"  # 0.2 s of A, 0.6 s of B
        assert index.dominant(2.5, 2.8) == "B"  # equal overlap: the earlier turn wins
        assert index.dominant(5.0, 6.0) == "Unknown"

    def test_a_word_without_length_still_gets_a_speaker(self):
        assert TurnIndex(self.TURNS).dominant(0.5, 0.5) == "A"

    def test_words_are_regrouped_by_speaker(self):
        segments = [
            Segment(0.1, 0.9, "Hello there.", [Word(0.1, 0.5, " Hello", 0.9), Word(0.5, 0.9, " there.", 0.7)]),
            Segment(1.1, 2.3, "How are you?", [Word(1.1, 1.5, " How", 0.8), Word(1.5, 2.3, " are you?", 0.8)]),
        ]
        result = assign_speakers(segments, Diarization(self.TURNS[:2]), label_prefix="Person")
        assert [(s.speaker, s.text) for s in result] == [
            ("Person 1", "Hello there."),
            ("Person 2", "How are you?"),
        ]
        assert result[0].confidence == pytest.approx(0.8)
        assert (result[1].start, result[1].end) == (1.1, 2.3)

    def test_a_speaker_change_inside_a_sentence_splits_it(self):
        segments = [Segment(0.0, 2.0, "x", [Word(0.2, 0.8, " Yes"), Word(1.2, 1.8, " no")])]
        result = assign_speakers(segments, Diarization(self.TURNS[:2]))
        assert [(s.speaker, s.text) for s in result] == [("Speaker 1", "Yes"), ("Speaker 2", "no")]

    def test_segments_without_word_times_are_attributed_whole(self):
        segments = [Segment(0.1, 0.9, "你好。"), Segment(0.9, 1.0, "再见。"), Segment(1.2, 2.0, "Hi.")]
        result = assign_speakers(segments, Diarization(self.TURNS[:2]))
        assert [(s.speaker, s.text) for s in result] == [("Speaker 1", "你好。再见。"), ("Speaker 2", "Hi.")]

    def test_exclusive_turns_are_preferred(self):
        diarization = Diarization([Turn(0, 2, "A"), Turn(0, 2, "B")], exclusive=[Turn(0, 2, "B")])
        result = assign_speakers([Segment(0.5, 1.0, "Hi.")], diarization)
        assert result[0].speaker == "Speaker 1" and len(result) == 1
        assert diarization.for_alignment() == [Turn(0, 2, "B")]

    def test_unknown_speaker_and_long_pause(self):
        segments = [Segment(0.2, 0.6, "One."), Segment(20.0, 20.5, "Two."), Segment(40.0, 41.0, "Three.")]
        result = assign_speakers(segments, Diarization([Turn(0, 30, "A")]), max_gap=10.0)
        assert [(s.speaker, s.text) for s in result] == [
            ("Speaker 1", "One."), ("Speaker 1", "Two."), ("Unknown", "Three."),
        ]

    def test_a_word_between_turns_goes_to_the_nearest_speaker(self):
        index = TurnIndex([Turn(0.0, 1.0, "A"), Turn(3.0, 4.0, "B")])
        assert index.speaker(1.2, 1.4) == "A"
        assert index.speaker(2.6, 2.8) == "B"
        assert index.speaker(6.9, 7.2) == "B"  # 2.9 s away
        assert index.speaker(7.1, 7.4) == "Unknown"  # too far to guess

    @staticmethod
    def _speakers(words, turns):
        segments = [Segment(words[0].start, words[-1].end, "x", words)]
        result = assign_speakers(segments, Diarization(turns))
        return [(s.speaker, s.text) for s in result]

    def test_a_late_speaker_change_does_not_split_a_sentence(self):
        # The model hears B start 0.4 s late, so "Well" sticks to A's question.
        words = [
            Word(0.0, 0.3, " Are"), Word(0.3, 0.6, " you"), Word(0.6, 1.0, " sure?"),
            Word(1.1, 1.4, " Well"), Word(1.4, 1.7, " I"), Word(1.7, 2.0, " think"), Word(2.0, 2.3, " so."),
        ]
        assert self._speakers(words, [Turn(0.0, 1.45, "A"), Turn(1.45, 3.0, "B")]) == [
            ("Speaker 1", "Are you sure?"), ("Speaker 2", "Well I think so."),
        ]

    def test_real_interjections_are_kept(self):
        turns = [Turn(0.0, 1.0, "A"), Turn(1.0, 1.4, "B"), Turn(1.4, 3.0, "A")]
        own_sentence = [
            Word(0.0, 0.4, " I"), Word(0.4, 1.0, " went."), Word(1.0, 1.4, " Yes."),
            Word(1.4, 2.0, " To"), Word(2.0, 2.4, " the"), Word(2.4, 3.0, " shop."),
        ]
        assert [s for s, _ in self._speakers(own_sentence, turns)] == ["Speaker 1", "Speaker 2", "Speaker 1"]
        # inside a sentence, but between pauses
        paused = [Word(0.0, 0.2, " I"), Word(1.05, 1.35, " mhm"), Word(2.2, 2.4, " went"), Word(2.4, 2.8, " home.")]
        assert len(self._speakers(paused, turns)) == 3
        # no punctuation to tell sentences apart
        bare = [Word(w.start, w.end, w.text.rstrip(".")) for w in own_sentence]
        assert len(self._speakers(bare, turns)) == 3

    def test_long_monologues_can_be_cut_at_sentence_ends(self):
        words = [Word(float(i), i + 0.9, f" s{i}.") for i in range(10)]
        segments = [Segment(0, 10, "x", words)]
        diarization = Diarization([Turn(0, 10, "A")])
        assert len(assign_speakers(segments, diarization)) == 1
        cut = assign_speakers(segments, diarization, max_segment_seconds=3.0)
        assert [s.text for s in cut] == ["s0. s1. s2. s3.", "s4. s5. s6. s7.", "s8. s9."]

    def test_without_speakers(self):
        result = without_speakers([Segment(1.0, 2.0, "b", confidence=0.5), Segment(0.0, 1.0, "a")])
        assert [(s.start, s.speaker, s.text) for s in result] == [(0.0, None, "a"), (1.0, None, "b")]


class TestWhisperAdapter:
    def _engine(self, tmp_path, device="cpu", options=None):
        return engines.create(catalog.get("whisper-tiny"), tmp_path, device, options)

    FIRST_TIME = 50364  # the token of 0.00 seconds

    def _raw(self, start, end, text, window=0.0, **fields):
        """A segment as faster-whisper returns it: ``window`` is where its 30 seconds start."""
        tokens = [self.FIRST_TIME + round((t - window) / 0.02) for t in (start, end)]
        fields = {"words": None, "avg_logprob": -0.1, **fields}
        return SimpleNamespace(
            start=start, end=end, text=text, seek=round(window * 100),
            tokens=[tokens[0], 1000, tokens[1]], **fields,
        )

    def _fake_model(self, segments=None, sound=3.0):
        words = [SimpleNamespace(start=0.0, end=0.5, word=" Hello", probability=0.9)]
        segments = segments or [
            self._raw(0.0, 1.5, " Hello there.", words=words),
            self._raw(1.5, 1.6, "  "),
            self._raw(1.6, 2.5, " How are you?", avg_logprob=-0.2),
        ]
        model = Mock()
        model.hf_tokenizer.token_to_id.side_effect = {"<|notimestamps|>": self.FIRST_TIME - 1}.get
        model.transcribe.return_value = (
            iter(segments),
            SimpleNamespace(language="en", language_probability=0.97, duration_after_vad=sound),
        )
        return model

    def _texts(self, tmp_path, segments, seconds, sound=None, times="segment"):
        audio = Audio(np.zeros(int(16000 * seconds), dtype=np.float32))
        model = self._fake_model(segments, sound or seconds)
        with patch("faster_whisper.WhisperModel", return_value=model):
            engine = self._engine(tmp_path)
            engine.load()
        result = engine.transcribe(audio, times=times).segments
        for segment in result:
            assert segment.start <= segment.end <= audio.duration
            assert all(w.start <= w.end <= audio.duration for w in segment.words)
        return [s.text for s in result]

    @pytest.mark.parametrize(
        "device,options,expected",
        [
            ("cpu", None, [("cpu", "int8")]),
            ("cuda", None, [("cuda", "float16")]),
            ("mps", None, [("cpu", "int8")]),
            ("mps", {"apple_gpu": True}, [("mps", "float32")]),
        ],
    )
    def test_device_and_precision(self, tmp_path, device, options, expected):
        with patch("faster_whisper.WhisperModel") as model_class, \
                patch("ctranslate2.get_supported_compute_types", return_value={"float16", "float32"}), \
                patch("onnxruntime.disable_telemetry_events") as no_tracking:
            engine = self._engine(tmp_path, device, options)
            engine.load()
        no_tracking.assert_called_once_with()  # before the voice detector can start
        calls = [(c.kwargs["device"], c.kwargs["compute_type"]) for c in model_class.call_args_list]
        assert calls == expected
        assert model_class.call_args.args == (str(tmp_path),)
        assert model_class.call_args.kwargs["local_files_only"] is True
        assert bool(engine.device_note) == (device == "mps" and not options)

    def test_an_older_nvidia_card_gets_a_precision_it_can_run(self, tmp_path):
        with patch("faster_whisper.WhisperModel") as model_class, \
                patch("ctranslate2.get_supported_compute_types", return_value={"float32", "int8"}):
            self._engine(tmp_path, "cuda").load()
        assert model_class.call_args.kwargs["compute_type"] == "float32"

    def test_threads_follow_the_processor(self, monkeypatch, tmp_path):
        from speech_pipeline.engines import faster_whisper_asr as adapter

        for cores, expected in ((2, 2), (4, 4), (8, 5), (18, 12), (None, 4)):
            monkeypatch.setattr(adapter.os, "cpu_count", lambda cores=cores: cores)
            assert adapter.cpu_threads() == expected
        with patch("faster_whisper.WhisperModel") as model_class:
            self._engine(tmp_path).load()
        assert model_class.call_args.kwargs["cpu_threads"] == 4

    def test_the_faulty_voice_detector_is_replaced(self, monkeypatch, tmp_path):
        import hashlib

        from faster_whisper import vad, version
        from speech_pipeline.engines import faster_whisper_asr as adapter

        # the file from faster-whisper's repository, commit 2eeafe05
        assert hashlib.sha256(adapter.VAD_MODEL.read_bytes()).hexdigest() == (
            "914fd98ac0a73d69ba1e70c9b1d66acb740eff90500dfde08b89a961b168a6a9"
        )
        original = object()
        monkeypatch.setattr(vad, "get_vad_model", original)
        with patch("faster_whisper.WhisperModel"):
            self._engine(tmp_path).load()
        assert vad.get_vad_model is adapter._fixed_vad_model
        assert vad.get_speech_timestamps(np.zeros(16000 * 5, dtype=np.float32)) == []

        monkeypatch.setattr(vad, "get_vad_model", original)
        monkeypatch.setattr(version, "__version__", "1.2.2")
        assert adapter.use_fixed_voice_detector() is False  # a newer release has its own fix
        assert vad.get_vad_model is original

    def test_apple_gpu_falls_back_to_the_processor(self, tmp_path):
        with patch("faster_whisper.WhisperModel", side_effect=[RuntimeError("no metal"), Mock()]) as model_class:
            engine = self._engine(tmp_path, "mps", {"apple_gpu": True})
            engine.load()
        assert model_class.call_args.kwargs["device"] == "cpu"
        assert engine.device_note

    @pytest.mark.parametrize("times,word_timestamps", [("none", False), ("segment", False), ("word", True)])
    def test_transcribe(self, tmp_path, times, word_timestamps):
        model = self._fake_model()
        with patch("faster_whisper.WhisperModel", return_value=model):
            engine = self._engine(tmp_path)
            engine.load()
        progress = []
        transcript = engine.transcribe(
            AUDIO, language="en", times=times, ctx=RunContext(progress=progress.append)
        )
        args, kwargs = model.transcribe.call_args
        assert args[0] is AUDIO.samples  # the decoded audio itself, never a path
        assert kwargs == {"language": "en", "word_timestamps": word_timestamps, "vad_filter": True}
        assert [s.text for s in transcript.segments] == ["Hello there.", "How are you?"]
        assert transcript.segments[0].words == [Word(0.0, 0.5, " Hello", 0.9)]
        assert transcript.segments[0].confidence == pytest.approx(np.exp(-0.1))
        assert (transcript.language, transcript.language_probability) == ("en", 0.97)
        assert progress[-1] == 1.0 and progress == sorted(progress)

    def test_whisper_sees_only_the_last_words_it_wrote(self, tmp_path):
        import inspect

        from faster_whisper import WhisperModel
        from speech_pipeline.engines import faster_whisper_asr as adapter

        # what faster-whisper calls before each window
        assert list(inspect.signature(WhisperModel.get_prompt).parameters)[:3] == [
            "self", "tokenizer", "previous_tokens",
        ]
        model = self._fake_model()
        build = model.get_prompt
        with patch("faster_whisper.WhisperModel", return_value=model):
            self._engine(tmp_path).load()
        tokenizer = Mock()
        tokenizer.decode.return_value = " after all, and"
        for written in (0, 10, 500):
            tokens = list(range(written))
            assert model.get_prompt(tokenizer, tokens, prefix=None) is build.return_value
            build.assert_called_with(tokenizer, tokens[-adapter._OWN_TEXT:], prefix=None)
            assert len(tokens) == written  # faster-whisper keeps its own list

        # Text without punctuation would make Whisper leave it out from then on.
        for text, shown in (("he's in the mantel-board", []), ("你好，再见", [1, 2]), ("यह है।", [1, 2])):
            tokenizer.decode.return_value = text
            model.get_prompt(tokenizer, [1, 2])
            build.assert_called_with(tokenizer, shown)

    @pytest.mark.parametrize(
        "window,start,end,text",
        [
            (59.46, 59.64, 59.96, "like I said,"),  # only the pause after the last word is left
            (59.84, 59.84, 89.82, "Thank you."),
            (59.12, 59.12, 89.1, "Thank you for watching."),  # claims the whole 30 seconds
            (58.48, 71.6, 73.52, "you"),  # starts after the end
        ],
    )
    def test_text_invented_after_the_end_is_dropped(self, tmp_path, window, start, end, text):
        segments = [self._raw(53.4, 59.4, " before he says,", 30.0), self._raw(start, end, text, window)]
        assert self._texts(tmp_path, segments, 60.0, sound=59.85) == ["before he says,"]

    def test_invented_text_is_found_when_silence_was_removed(self, tmp_path):
        # 40 s of 100 are silence at the end, so the times alone look possible.
        segments = [self._raw(53.4, 59.4, " Goodbye.", 30.0), self._raw(59.27, 89.25, " Thank you.", 59.27)]
        assert self._texts(tmp_path, segments, 100.0, sound=60.0) == ["Goodbye."]

    def test_whisper_does_not_work_on_what_is_left_after_the_last_word(self, tmp_path):
        def decode():
            yield self._raw(30.0, 36.0, " and can discover", 30.0)
            yield self._raw(53.4, 59.6, " before he says,", 30.0)
            raise AssertionError("the last 0.4 seconds were decoded")

        assert self._texts(tmp_path, decode(), 60.0) == ["and can discover", "before he says,"]

    @pytest.mark.parametrize(
        "window,start,end",
        [(59.15, 59.15, 60.15), (58.56, 58.56, 60.0), (58.04, 58.04, 68.0), (50.0, 50.0, 80.0)],
    )
    def test_real_words_at_the_end_are_kept(self, tmp_path, window, start, end):
        segments = [self._raw(43.4, 48.0, " after all,", 30.0), self._raw(start, end, " one minute", window)]
        assert self._texts(tmp_path, segments, 60.0) == ["after all,", "one minute"]

    def test_a_very_short_recording_is_not_a_leftover(self, tmp_path):
        assert self._texts(tmp_path, [self._raw(0.0, 1.0, " Yes.")], 0.4) == ["Yes."]

    def test_times_stop_at_the_end_of_the_recording(self, tmp_path):
        words = [SimpleNamespace(start=2.6, end=3.4, word=" guard.", probability=0.9)]
        segments = [self._raw(1.0, 4.0, " under the guard.", words=words)]
        assert self._texts(tmp_path, segments, 3.0, times="word") == ["under the guard."]

    def test_cancel_stops_between_segments(self, tmp_path):
        with patch("faster_whisper.WhisperModel", return_value=self._fake_model()):
            engine = self._engine(tmp_path)
            engine.load()
        with pytest.raises(Cancelled):
            engine.transcribe(AUDIO, ctx=RunContext(cancelled=lambda: True))


class TestPyannoteAdapter:
    def test_audio_is_passed_as_a_waveform(self, tmp_path):
        from pyannote.core import Annotation, Segment as Span

        annotation, exclusive = Annotation(), Annotation()
        annotation[Span(0.0, 1.0)] = "SPEAKER_00"
        annotation[Span(0.8, 2.0)] = "SPEAKER_01"
        exclusive[Span(0.0, 1.0)] = "SPEAKER_00"
        exclusive[Span(1.0, 2.0)] = "SPEAKER_01"
        seen = {}

        def run(file, hook=None, **params):
            seen.update(file=file, params=params)
            hook("segmentation", None, total=4, completed=2)
            hook("embeddings", None, total=4, completed=4)
            return SimpleNamespace(
                speaker_diarization=annotation, exclusive_speaker_diarization=exclusive
            )

        engine = engines.create(catalog.get("pyannote-community-1"), tmp_path, "cpu")
        with patch("pyannote.audio.Pipeline.from_pretrained", return_value=Mock(side_effect=run)) as load:
            engine.load()
        assert load.call_args.args == (str(tmp_path),)  # a folder: no download, no token

        progress = []
        result = engine.diarize(
            AUDIO, min_speakers=2, max_speakers=3, ctx=RunContext(progress=progress.append)
        )
        waveform = seen["file"]["waveform"]
        assert tuple(waveform.shape) == (1, 16000 * 3) and seen["file"]["sample_rate"] == 16000
        assert seen["params"] == {"min_speakers": 2, "max_speakers": 3}
        assert result.turns == [Turn(0.0, 1.0, "SPEAKER_00"), Turn(0.8, 2.0, "SPEAKER_01")]
        assert result.exclusive == [Turn(0.0, 1.0, "SPEAKER_00"), Turn(1.0, 2.0, "SPEAKER_01")]
        assert progress == sorted(progress) and progress[-1] == 1.0

    def test_older_pipelines_return_a_bare_annotation(self, tmp_path):
        from pyannote.core import Annotation, Segment as Span

        annotation = Annotation()
        annotation[Span(0.0, 1.0)] = "SPEAKER_00"
        engine = engines.create(catalog.get("pyannote-community-1"), tmp_path, "cpu")
        with patch("pyannote.audio.Pipeline.from_pretrained", return_value=Mock(return_value=annotation)):
            engine.load()
        result = engine.diarize(AUDIO)
        assert result.turns == [Turn(0.0, 1.0, "SPEAKER_00")] and result.exclusive is None


class TestCohereAdapter:
    def test_spaced_words_rebuild_the_text(self):
        text = "Yesterday it was, uh, 35 degrees."
        timed = [("Yesterday", 0.9, 1.5), ("it", 1.5, 1.6), ("was,", 1.6, 2.0), ("uh,", 2.0, 2.2),
                 ("35", 2.2, 2.6), ("degrees.", 2.6, 3.1)]
        words = attach_words(text, timed, spaced=True)
        assert join_text(w.text for w in words) == text
        assert [w.text for w in words][:3] == ["Yesterday", " it", " was,"]
        assert (words[0].start, words[-1].end) == (0.9, 3.1)

    def test_punctuation_the_aligner_dropped_is_put_back(self):
        # In Chinese and Japanese, punctuation has no time of its own.
        text = "「你好」，再见。"
        timed = [("你", 0.0, 0.2), ("好", 0.2, 0.4), ("再", 0.6, 0.8), ("见", 0.8, 1.0)]
        words = attach_words(text, timed, spaced=False)
        assert [w.text for w in words] == ["「你", "好」，", "再", "见。"]
        assert join_text(w.text for w in words) == text

    def test_the_transcript_spelling_wins_over_the_aligner(self):
        # The aligner works on normalised text, so words can come back respelled.
        timed = [("strasse", 0.0, 0.5), ("ja", 0.5, 0.8), ("ja", 0.9, 1.1)]
        words = attach_words("Die Straße, ja ja!", [("die", 0.0, 0.1)] + timed, spaced=True)
        assert [w.text for w in words] == ["Die", " Straße,", " ja", " ja!"]

    def test_words_beyond_the_transcript_are_kept(self):
        words = attach_words("Hi", [("Hi", 0.0, 0.2), ("extra", 0.2, 0.4)], spaced=True)
        assert [w.text for w in words] == ["Hi", " extra"]

    def test_it_stays_on_the_processor_with_intel_graphics(self, tmp_path):
        with patch("transformers.AutoProcessor.from_pretrained") as processor, patch(
            "transformers.AutoModelForSpeechSeq2Seq.from_pretrained"
        ) as model:
            processor.return_value.feature_extractor = SimpleNamespace(
                max_audio_clip_s=35, overlap_chunk_second=5
            )
            engine = engines.create(catalog.get("cohere-transcribe-2"), tmp_path, "intel")
            engine.load()
        model.return_value.to.assert_called_once_with("cpu")

    def test_unsupported_language_is_refused(self, tmp_path):
        engine = engines.create(catalog.get("cohere-transcribe-2"), tmp_path, "cpu")
        engine._model, engine._processor = Mock(), Mock()
        with pytest.raises(ValueError, match="does not support the language 'sv'"):
            engine.transcribe(AUDIO, language="sv")


@pytest.mark.integration
class TestNemotronAdapter:
    """Runs the real model class with tiny random weights: no download needed."""

    @pytest.fixture
    def model_dir(self, tmp_path) -> Path:
        import torch
        from transformers import (
            Nemotron3DiarizationConfig,
            Nemotron3DiarizationForAudioFrameClassification,
            Nemotron3DiarizationProcessor,
            NemotronAsrStreamingFeatureExtractor,
        )

        torch.manual_seed(0)
        config = Nemotron3DiarizationConfig(
            audio_config={
                "hidden_size": 32, "intermediate_size": 64, "num_hidden_layers": 2,
                "num_attention_heads": 4, "num_key_value_heads": 4, "num_mel_bins": 128,
            },
            head_config={"audio_hidden_size": 32, "hidden_size": 16, "num_speakers": 8},
            chunk_length=340,
        )
        Nemotron3DiarizationForAudioFrameClassification(config).save_pretrained(tmp_path)
        extractor = NemotronAsrStreamingFeatureExtractor(feature_size=128)
        Nemotron3DiarizationProcessor(feature_extractor=extractor).save_pretrained(tmp_path)
        return tmp_path

    def test_turns_come_out_in_seconds(self, model_dir):
        rng = np.random.default_rng(0)
        audio = Audio(rng.normal(0, 0.1, 16000 * 40).astype(np.float32))
        # Stays on the processor when the computer has Intel graphics.
        engine = engines.create(catalog.get("nemotron-3-diarization"), model_dir, "intel")
        engine.load()
        progress = []
        result = engine.diarize(audio, max_speakers=3, ctx=RunContext(progress=progress.append))
        assert progress == sorted(progress) and progress[-1] == 1.0
        assert len(progress) >= 3  # 40 s is more than one chunk of the model
        assert all(0 <= t.start < t.end <= audio.duration + 0.01 for t in result.turns)
        assert all(t.speaker.startswith("SPEAKER_0") for t in result.turns)
        with pytest.raises(Cancelled):
            engine.diarize(audio, ctx=RunContext(cancelled=lambda: True))
