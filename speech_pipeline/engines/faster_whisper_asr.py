"""Whisper through faster-whisper (CTranslate2)."""

from __future__ import annotations

import functools
import logging
import math
import os
import sys
from pathlib import Path
from typing import Any, List, Optional

import numpy as np

from .. import intel, privacy
from ..audio import Audio
from . import whisper_encoder
from .base import (
    TIMES_SEGMENT,
    TIMES_WORD,
    RunContext,
    Segment,
    Transcriber,
    Transcript,
    Word,
)

logger = logging.getLogger(__name__)

VAD_MODEL = Path(__file__).resolve().parent.parent / "assets" / "silero_vad_v6.2.onnx"
# The last faster-whisper release that ships the faulty voice detector.
_FAULTY_VAD_RELEASE = (1, 2, 1)


def use_fixed_voice_detector() -> bool:
    """Replace the voice detector of faster-whisper 1.2.1, which loses speech.

    That release ships Silero VAD v6, which takes phone-quality voices for
    noise, so whole passages are missing from the transcript without any
    warning. The project has since moved to v6.2 but not released it; that
    file is shipped here. Newer releases keep the detector they come with.
    """
    from faster_whisper import vad, version

    release = tuple(int(part) for part in version.__version__.split(".")[:3] if part.isdigit())
    if release > _FAULTY_VAD_RELEASE:
        return False
    vad.get_vad_model = _fixed_vad_model
    return True


@functools.lru_cache(maxsize=1)
def _fixed_vad_model() -> Any:
    from faster_whisper.vad import SileroVADModel

    return SileroVADModel(str(VAD_MODEL))


def cpu_threads() -> int:
    """How many processor threads Whisper gets.

    faster-whisper uses 4 unless told otherwise. On an 18-core M5 Max, 12
    threads were about 20% faster than 4, and using all 18 was no better than
    4. Two thirds of the cores also leaves the computer usable meanwhile.
    """
    cores = os.cpu_count() or 4
    return max(min(4, cores), round(cores * 2 / 3))


# How much of its own text (tokens) Whisper sees before each window; its default is 223.
_OWN_TEXT = 64
_PUNCTUATION = frozenset(".,?!;:…。，、？！；：।؟،")


def _shorten_own_text(model: Any) -> None:
    """Show Whisper only the last words it wrote, so that it does not repeat itself.

    With its whole default share of earlier text, large-v3 copies phrases from it
    over and over. It also gets stuck in text without any punctuation, where the
    same happens, so such text is not shown at all. Never showing any
    (``condition_on_previous_text=False``) is worse: the style then changes
    between windows, up to captions in capitals that skip speech, and the small
    models make more mistakes.
    """
    build = model.get_prompt

    def get_prompt(tokenizer: Any, previous_tokens: List[int], *args: Any, **kwargs: Any) -> Any:
        shown = previous_tokens[-_OWN_TEXT:]
        if _PUNCTUATION.isdisjoint(tokenizer.decode(shown)):
            shown = []
        return build(tokenizer, shown, *args, **kwargs)

    model.get_prompt = get_prompt


# What is left at the end holds no word when it is this short (seconds): it is the
# 0.4 s that the voice filter keeps after speech, and rounding.
_NO_WORD = 0.45
# With less sound than _LITTLE_SOUND in the last window, text that claims to end
# more than _LATE_END after it is invented (seconds). Seen: up to 9 s for real
# words, 13 to 30 s for invented ones, which had at most 1.6 s of sound.
_LITTLE_SOUND = 3.0
_LATE_END = 10.0


def _is_invented(raw: Any, start: float, end: float, sound: float) -> bool:
    """Whether Whisper made this segment up in a last window with hardly any sound.

    Whisper always sees 30 seconds. When it stops just before the end, the rest
    becomes a window of its own that is nearly all padding, and it fills that
    with a "Thank you." or a sentence it read before. ``start``, ``end`` and
    ``sound``, the length, count the audio that Whisper got, without the silence.
    """
    left = sound - raw.seek / 100
    if raw.seek > 0 and left < _NO_WORD:
        return True
    return start >= sound or (left < _LITTLE_SOUND and end > sound + _LATE_END)


class WhisperTranscriber(Transcriber):
    """Options: ``apple_gpu`` (bool) runs on Apple's GPU when the device is
    ``mps``. CTranslate2 still calls that backend experimental, so it is off
    unless asked for."""

    def __init__(self, *args: Any, **kwargs: Any):
        super().__init__(*args, **kwargs)
        self._model: Any = None
        self._on_cpu_instead = False
        self._encoder: Optional[intel.Network] = None

    @property
    def device_note(self) -> Optional[str]:
        if self._on_cpu_instead:
            return (
                "Whisper runs on the processor. Its Apple GPU support is experimental "
                "and can be switched on in the settings."
            )
        if self._encoder is not None:
            return None
        return super().device_note

    def load(self) -> None:
        if self.device == "cuda" and sys.platform == "win32":
            # torch's wheel carries the CUDA libraries CTranslate2 needs; importing
            # it first puts them on the DLL search path.
            import torch  # noqa: F401

        # faster-whisper's voice detector runs on ONNX Runtime.
        privacy.silence_onnxruntime()

        from faster_whisper import WhisperModel

        use_fixed_voice_detector()

        def open_model(device: str, compute_type: str) -> Any:
            model = WhisperModel(
                str(self.model_dir),
                device=device,
                compute_type=compute_type,
                cpu_threads=cpu_threads(),
                local_files_only=True,
            )
            _shorten_own_text(model)
            return model

        self._on_cpu_instead = False
        if self.device == "cuda":
            # Cards older than the RTX and GTX 16 series cannot run float16.
            import ctranslate2

            types = ctranslate2.get_supported_compute_types("cuda")
            self._model = open_model("cuda", "float16" if "float16" in types else "float32")
            return
        if self.device == "mps" and self.options.get("apple_gpu"):
            try:
                self._model = open_model("mps", "float32")
                return
            except Exception as exc:
                logger.warning(
                    "Whisper could not use the Apple GPU (%s); using the processor.", exc
                )
        self._on_cpu_instead = self.device == "mps"
        self._model = open_model("cpu", "int8")
        if self.device == "intel":
            self._move_encoder()

    def _move_encoder(self) -> None:
        """Run the encoder on the Intel graphics, the rest on the processor."""
        try:
            gpu = intel.find()
            if gpu is None:
                raise RuntimeError("none found")
            file = self.model_dir.absolute() / "model.bin"
            if not whisper_encoder.is_worthwhile(whisper_encoder.read_weights(file)):
                return
            builder = "speech_pipeline.engines.whisper_encoder:build"
            self._encoder = intel.Network(gpu, builder, str(file))
        except Exception as exc:
            logger.warning("Whisper cannot use the Intel graphics: %s", exc)
            return

        import ctranslate2

        on_processor = self._model.encode

        def encode(features: np.ndarray) -> Any:
            if self._encoder is not None:
                try:
                    one = features.reshape(1, *features.shape[-2:]).astype(np.float32)
                    return ctranslate2.StorageView.from_array(self._encoder(one))
                except Exception as exc:
                    logger.warning("The Intel graphics failed (%s); using the processor.", exc)
                    self._drop_encoder()
            return on_processor(features)

        self._model.encode = encode

    def _drop_encoder(self) -> None:
        if self._encoder is not None:
            self._encoder.close()
        self._encoder = None

    def close(self) -> None:
        self._model = None
        self._drop_encoder()

    def transcribe(
        self,
        audio: Audio,
        *,
        language: Optional[str] = None,
        times: str = TIMES_SEGMENT,
        ctx: Optional[RunContext] = None,
    ) -> Transcript:
        if self._model is None:
            raise RuntimeError("Whisper model not loaded")
        ctx = ctx or RunContext()

        # vad_filter drops silence before language detection and decoding;
        # faster-whisper maps the times back onto the original audio.
        raw_segments, info = self._model.transcribe(
            audio.samples,
            language=language,
            word_timestamps=times == TIMES_WORD,
            vad_filter=True,
        )

        first_time = self._model.hf_tokenizer.token_to_id("<|notimestamps|>") + 1
        sound = info.duration_after_vad
        total = max(audio.duration, 1e-6)
        segments: List[Segment] = []
        # The generator decodes as it is read, so this loop is where time goes.
        for raw in raw_segments:
            ctx.check()
            ctx.report(raw.end / total)
            text = (raw.text or "").strip()
            if not text:
                continue
            # The times Whisper wrote; those of ``raw`` have the silence put back.
            spoken = [
                raw.seek / 100 + (t - first_time) * 0.02 for t in raw.tokens if t >= first_time
            ]
            if spoken and _is_invented(raw, spoken[0], spoken[-1], sound):
                break
            words = [
                Word(
                    start=min(float(w.start), audio.duration),
                    end=min(float(w.end), audio.duration),
                    text=w.word or "",
                    probability=getattr(w, "probability", None),
                )
                for w in (getattr(raw, "words", None) or [])
                if w is not None and w.start is not None and w.end is not None
            ]
            confidence = None
            avg_logprob = getattr(raw, "avg_logprob", None)
            if avg_logprob is not None:
                confidence = math.exp(float(avg_logprob))
            # Whisper's times can run past the end of the recording.
            start, end = (min(float(t), audio.duration) for t in (raw.start, raw.end))
            segments.append(Segment(start, end, text, words, confidence))
            if spoken and spoken[-1] > sound - _NO_WORD:
                break  # before Whisper spends time on what is left, with up to five retries
        ctx.report(1.0)
        return Transcript(
            segments,
            language=getattr(info, "language", None),
            language_probability=getattr(info, "language_probability", None),
        )
