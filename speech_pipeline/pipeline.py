"""Main speech recognition and speaker diarization pipeline.

The pipeline decodes a file once, hands the same audio to a speaker model and
a speech model, and combines their answers. It knows the two engine
interfaces only (``speech_pipeline.engines``): which models run is decided by
the configuration, and they can be swapped without touching this file.
"""

from __future__ import annotations

import gc
import logging
from dataclasses import replace
from pathlib import Path
from typing import Callable, Dict, Optional, Union

from . import catalog, engines
from .align import assign_speakers, without_speakers
from .audio import Audio, decode, validate_clip, validate_media_path
from .config import Config
from .devices import resolve_device
from .engines.base import (
    TIMES_NONE,
    TIMES_SEGMENT,
    TIMES_WORD,
    Cancelled,
    Diarization,
    Diarizer,
    Engine,
    RunContext,
    Transcriber,
    Transcript,
)
from .export import save_diarization, save_result
from .models import TranscriptionResult
from .store import ModelStore

logger = logging.getLogger(__name__)

# Stage names passed to progress callbacks.
STAGE_LOAD = "load"
STAGE_DECODE = "decode"
STAGE_DIARIZE = "diarize"
STAGE_TRANSCRIBE = "transcribe"
STAGE_FINISH = "finish"

ProgressCallback = Callable[[str, float], None]
CancelCheck = Callable[[], bool]

__all__ = ["Cancelled", "SpeechPipeline"]


class SpeechPipeline:
    """Speech recognition pipeline with optional timestamps and speaker diarization.

    Modes (``config.mode``):
      * ``transcribe`` - speech model only, plain-text transcript
      * ``timestamps`` - speech model with segment timestamps (SRT/VTT/JSON/TXT)
      * ``diarize``    - full pipeline: word timestamps + a speaker model

    Models are looked up in the catalogue (``config.asr_model`` and
    ``config.diarization_model``) and must already be on this computer: the
    pipeline never downloads anything. The speaker model is only loaded in
    ``diarize`` mode.
    """

    def __init__(
        self,
        config: Optional[Config] = None,
        asr_model: Optional[str] = None,
        diarization_model: Optional[str] = None,
        device: Optional[str] = None,
        mode: Optional[str] = None,
        *,
        store: Optional[ModelStore] = None,
        load: bool = True,
        whisper_model: Optional[str] = None,
        pyannote_model: Optional[str] = None,
    ):
        """
        Args:
            config: Configuration object (default: read from the environment)
            asr_model: Speech model override, a catalogue id such as
                ``whisper-large-v3`` or ``cohere-transcribe-2``
            diarization_model: Speaker model override
            device: 'cpu', 'cuda', 'mps', 'intel' or None for the best available
            mode: Pipeline mode override ('transcribe', 'timestamps', 'diarize')
            store: Where models are looked up (default: the standard folders)
            load: Load the models now; pass False to call ``load()`` later
            whisper_model, pyannote_model: Older names of the two overrides
        """
        self.config = config or Config.from_env()
        self.store = store or ModelStore()
        self._requested_device = device
        self.device = resolve_device(device)
        self._transcriber: Optional[Transcriber] = None
        self._diarizer: Optional[Diarizer] = None

        self.configure(
            asr_model=asr_model or whisper_model,
            diarization_model=diarization_model or pyannote_model,
            mode=mode,
            load=False,
        )
        logger.info("Using device: %s (mode: %s)", self.device, self.config.mode)
        if load:
            self.load()

    # -- models ---------------------------------------------------------------

    @property
    def mode(self) -> str:
        """Active pipeline mode."""
        return self.config.mode

    @property
    def transcriber(self) -> Optional[Transcriber]:
        return self._transcriber

    @property
    def diarizer(self) -> Optional[Diarizer]:
        return self._diarizer

    def configure(
        self,
        *,
        asr_model: Optional[str] = None,
        diarization_model: Optional[str] = None,
        mode: Optional[str] = None,
        device: Optional[str] = None,
        load: bool = True,
    ) -> None:
        """Change models, mode or device. Only what changed is loaded again."""
        if mode:
            self.config.mode = mode.lower()
        if asr_model:
            self.config.asr_model = asr_model
        if diarization_model:
            self.config.diarization_model = diarization_model
        self.config.validate()
        if device is not None and device != self._requested_device:
            self.device = resolve_device(device)
            self._requested_device = device
        self._drop_stale_engines()
        if load:
            self.load()

    def _drop_stale_engines(self) -> None:
        def stale(engine: Optional[Engine], spec: Optional[catalog.ModelSpec]) -> bool:
            return engine is not None and (
                spec is None
                or engine.spec.id != spec.id
                or engine.device != self.device
                or engine.options != {**spec.options, **self.config.engine_options}
            )

        wanted = self.config.diarization_spec if self.config.diarization_enabled else None
        if stale(self._transcriber, self.config.asr_spec):
            self._release("_transcriber")
        if stale(self._diarizer, wanted):
            self._release("_diarizer")

    def _release(self, attribute: str) -> None:
        engine = getattr(self, attribute)
        if engine is None:
            return
        engine.close()
        setattr(self, attribute, None)
        gc.collect()
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            if self.device == "mps":
                torch.mps.empty_cache()
        except Exception:  # freeing memory is best effort
            pass

    def _create(self, spec: catalog.ModelSpec) -> Engine:
        folder = self.store.require(spec)
        logger.info("Loading %s from %s", spec.name, folder)
        engine = engines.create(spec, folder, self.device, self.config.engine_options)
        try:
            engine.load()
        except Exception as exc:
            raise RuntimeError(f"Failed to load {spec.name}: {exc}") from exc
        if engine.device_note:
            logger.info(engine.device_note)
        return engine

    def load(self, on_progress: Optional[ProgressCallback] = None) -> None:
        """Load the configured models that are not loaded yet."""
        need_diarizer = self.config.diarization_enabled and self._diarizer is None
        steps = int(self._transcriber is None) + int(need_diarizer)
        done = 0

        def report() -> None:
            if on_progress is not None and steps:
                on_progress(STAGE_LOAD, done / steps)

        report()
        if self._transcriber is None:
            engine = self._create(self.config.asr_spec)
            assert isinstance(engine, Transcriber)
            self._transcriber = engine
            done += 1
            report()
        if need_diarizer:
            engine = self._create(self.config.diarization_spec)
            assert isinstance(engine, Diarizer)
            self._diarizer = engine
            done += 1
            report()

    def close(self) -> None:
        """Release both models."""
        self._release("_transcriber")
        self._release("_diarizer")

    # -- processing -----------------------------------------------------------

    def process(
        self,
        audio_path: Union[str, Path],
        min_speakers: Optional[int] = None,
        max_speakers: Optional[int] = None,
        output_path: Optional[str] = None,
        output_format: Optional[str] = None,
        diarization_output_path: Optional[str] = "",
        diarization_output_format: str = "txt",
        start: float = 0.0,
        duration: Optional[float] = None,
        language: Optional[str] = None,
        on_progress: Optional[ProgressCallback] = None,
        cancelled: Optional[CancelCheck] = None,
    ) -> TranscriptionResult:
        """Process an audio file, or the first audio track of a video.

        ``start``/``duration`` (seconds) limit processing to one part of the
        media; output timestamps still refer to the original timeline.

        Args:
            audio_path: Path to the input audio or video file
            min_speakers: Minimum number of speakers (diarize mode only)
            max_speakers: Maximum number of speakers (diarize mode only)
            output_path: Where to save the transcript (optional)
            output_format: 'txt', 'srt', 'vtt' or 'json'
            diarization_output_path: Where to save the raw speaker turns. An
                empty string (default) saves nothing; None saves next to the
                input as ``<name>_diarization``
            diarization_output_format: 'txt' (default), 'rttm' or 'json'
            language: Language code of the speech, None to detect it
            on_progress: Called with (stage, fraction between 0 and 1)
            cancelled: Called now and then; return True to stop with ``Cancelled``
        """
        source = validate_media_path(audio_path)
        validate_clip(start, duration)
        if diarization_output_path is None:
            diarization_output_path = str(source.parent / f"{source.stem}_diarization")

        if start or duration is not None:
            end = "end" if duration is None else f"{start + duration:g}s"
            logger.info("Processing only %gs to %s of %s", start, end, source.name)
        else:
            logger.info("Processing media file: %s", source)

        def decode_progress(fraction: float) -> None:
            if on_progress is not None:
                on_progress(STAGE_DECODE, fraction)

        try:
            audio = decode(
                source,
                start=start,
                duration=duration,
                sample_rate=self.config.sample_rate,
                progress=decode_progress,
                cancelled=cancelled,
            )
        except InterruptedError as exc:
            raise Cancelled() from exc

        return self.process_audio(
            audio,
            min_speakers=min_speakers,
            max_speakers=max_speakers,
            output_path=output_path,
            output_format=output_format,
            diarization_output_path=diarization_output_path,
            diarization_output_format=diarization_output_format,
            language=language,
            source_name=source.name,
            on_progress=on_progress,
            cancelled=cancelled,
        )

    def process_audio(
        self,
        audio: Audio,
        min_speakers: Optional[int] = None,
        max_speakers: Optional[int] = None,
        output_path: Optional[str] = None,
        output_format: Optional[str] = None,
        diarization_output_path: Optional[str] = "",
        diarization_output_format: str = "txt",
        language: Optional[str] = None,
        source_name: str = "audio",
        on_progress: Optional[ProgressCallback] = None,
        cancelled: Optional[CancelCheck] = None,
    ) -> TranscriptionResult:
        """Process audio that is already decoded. See :meth:`process`."""
        self.load(on_progress)
        if self._transcriber is None:
            raise RuntimeError("Speech model not loaded")

        def context(stage: str) -> RunContext:
            return RunContext(
                progress=lambda f: on_progress(stage, f) if on_progress else None,
                cancelled=cancelled or (lambda: False),
            )

        language = language or self.config.language
        diarization: Optional[Diarization] = None

        if self.config.diarization_enabled:
            if self._diarizer is None:
                raise RuntimeError("Diarization pipeline not loaded")
            logger.info("Performing speaker diarization...")
            ctx = context(STAGE_DIARIZE)
            ctx.check()
            ctx.report(0.0)
            diarization = self._diarizer.diarize(
                audio,
                min_speakers=min_speakers if min_speakers is not None else self.config.min_speakers,
                max_speakers=max_speakers if max_speakers is not None else self.config.max_speakers,
                ctx=ctx,
            )
            if diarization_output_path:
                try:
                    save_diarization(
                        diarization.turns,
                        source_name,
                        diarization_output_path,
                        diarization_output_format,
                        time_offset=audio.offset,
                    )
                except Exception as exc:  # the transcript matters more than this file
                    logger.warning("Failed to save diarization output: %s", exc)
        elif min_speakers is not None or max_speakers is not None:
            logger.info(
                "Ignoring min/max speakers: diarization is disabled in mode '%s'", self.mode
            )

        logger.info("Performing speech recognition...")
        # Word times are only needed to attribute words to speakers.
        times = {"transcribe": TIMES_NONE, "timestamps": TIMES_SEGMENT}.get(self.mode, TIMES_WORD)
        ctx = context(STAGE_TRANSCRIBE)
        ctx.check()
        ctx.report(0.0)
        transcript = self._transcriber.transcribe(audio, language=language, times=times, ctx=ctx)
        self._log_detected_language(transcript)

        if diarization is not None:
            segments = assign_speakers(
                transcript.segments,
                diarization,
                label_prefix=self.config.speaker_labels,
                max_segment_seconds=self.config.max_segment_seconds,
            )
        else:
            segments = without_speakers(transcript.segments)

        if audio.offset:
            segments = [
                replace(s, start=s.start + audio.offset, end=s.end + audio.offset) for s in segments
            ]

        speakers = sorted({s.speaker for s in segments if s.speaker})
        result = TranscriptionResult(
            segments=segments,
            total_duration=audio.duration,
            speakers=speakers,
            language=transcript.language,
            language_probability=transcript.language_probability,
        )

        if output_path:
            save_result(result, output_path, output_format or self.config.effective_output_format())
        if on_progress is not None:
            on_progress(STAGE_FINISH, 1.0)

        if self.config.diarization_enabled:
            logger.info(
                "Processing completed. Found %d speakers in %.2fs audio",
                len(speakers),
                audio.duration,
            )
        else:
            logger.info(
                "Processing completed. %d segments in %.2fs audio", len(segments), audio.duration
            )
        return result

    @staticmethod
    def _log_detected_language(transcript: Transcript) -> None:
        """Log the detected language so misdetections are visible."""
        if transcript.language is None:
            return
        probability = transcript.language_probability
        if probability is None:
            logger.info("Language: %s", transcript.language)
            return
        logger.info("Detected language: %s (probability %.2f)", transcript.language, probability)
        if probability < 0.5:
            logger.warning(
                "Low language-detection confidence (%.2f); the transcript may be "
                "in the wrong language.",
                probability,
            )

    def get_model_info(self) -> Dict[str, object]:
        """Get information about the configured models."""
        return {
            "mode": self.config.mode,
            "asr_model": self.config.asr_spec.id,
            "diarization_model": (
                self.config.diarization_spec.id if self.config.diarization_enabled else None
            ),
            "device": self.device,
            "sample_rate": self.config.sample_rate,
        }
