"""Configuration management for the speech pipeline."""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass, field
from typing import Any, Dict, Optional, Tuple

from dotenv import load_dotenv

from . import catalog

logger = logging.getLogger(__name__)

# Pipeline modes, from lightest to heaviest:
#   transcribe - speech recognition only, plain-text transcript
#   timestamps - speech recognition with segment timestamps (subtitles)
#   diarize    - full pipeline: timestamps + speaker diarization
MODE_TRANSCRIBE = "transcribe"
MODE_TIMESTAMPS = "timestamps"
MODE_DIARIZE = "diarize"
PIPELINE_MODES: Tuple[str, ...] = (MODE_TRANSCRIBE, MODE_TIMESTAMPS, MODE_DIARIZE)
DEFAULT_MODE = MODE_DIARIZE

# Output formats each mode can produce; the first entry is the mode's default.
MODE_OUTPUT_FORMATS: Dict[str, Tuple[str, ...]] = {
    MODE_TRANSCRIBE: ("txt",),
    MODE_TIMESTAMPS: ("srt", "vtt", "json", "txt", "maxqda", "nvivo"),
    MODE_DIARIZE: ("srt", "vtt", "json", "txt", "maxqda", "nvivo"),
}

# Models that earlier versions accepted and that are gone, with their successor.
_REPLACED_MODELS = {
    "pyannote/speaker-diarization-3.1": catalog.DEFAULT_DIARIZATION,
    "pyannote/speaker-diarization-3.0": catalog.DEFAULT_DIARIZATION,
}


def _replaced(name: str) -> str:
    successor = _REPLACED_MODELS.get(name.strip().lower())
    if successor is None:
        return name
    logger.warning("The model '%s' is no longer offered; using '%s'.", name, successor)
    return successor


@dataclass
class Config:
    """Configuration settings for the speech pipeline."""

    # Which stages to run (see PIPELINE_MODES)
    mode: str = DEFAULT_MODE

    # Models, by catalogue id (see speech_pipeline.catalog)
    asr_model: str = catalog.DEFAULT_ASR
    diarization_model: str = catalog.DEFAULT_DIARIZATION

    # Spoken language as a code such as "en"; None detects it
    language: Optional[str] = None

    # Processing settings
    min_speakers: Optional[int] = None
    max_speakers: Optional[int] = None

    # Output settings (None = the mode's default format)
    output_format: Optional[str] = None
    speaker_labels: str = "Speaker"
    # End a speaker's segment at the next sentence end once it is this long
    # (None = only when the speaker changes or pauses)
    max_segment_seconds: Optional[float] = None

    # Only used to download models whose terms must be accepted on Hugging Face
    huggingface_token: Optional[str] = None

    sample_rate: int = 16000

    # Passed to the engines, which pick out what they understand. For example
    # {"apple_gpu": True} lets Whisper use the Apple GPU (experimental).
    engine_options: Dict[str, Any] = field(default_factory=dict)

    # -- names used before models became pluggable ----------------------------

    @property
    def whisper_model(self) -> str:
        return self.asr_model

    @whisper_model.setter
    def whisper_model(self, value: str) -> None:
        self.asr_model = value

    @property
    def pyannote_model(self) -> str:
        return self.diarization_model

    @pyannote_model.setter
    def pyannote_model(self, value: str) -> None:
        self.diarization_model = value

    # -------------------------------------------------------------------------

    @classmethod
    def from_env(cls, env_file: Optional[str] = None) -> "Config":
        """Load configuration from environment variables."""
        if env_file:
            load_dotenv(env_file)
        else:
            load_dotenv()

        def number(name: str) -> Optional[int]:
            value = os.getenv(name)
            return int(value) if value else None

        return cls(
            mode=(os.getenv("PIPELINE_MODE") or DEFAULT_MODE).strip().lower(),
            asr_model=os.getenv("ASR_MODEL") or os.getenv("WHISPER_MODEL") or catalog.DEFAULT_ASR,
            diarization_model=_replaced(
                os.getenv("DIARIZATION_MODEL")
                or os.getenv("PYANNOTE_MODEL")
                or catalog.DEFAULT_DIARIZATION
            ),
            language=(os.getenv("SPEECH_LANGUAGE") or "").strip().lower() or None,
            huggingface_token=os.getenv("HUGGINGFACE_TOKEN") or None,
            output_format=(os.getenv("OUTPUT_FORMAT") or "").strip().lower() or None,
            speaker_labels=os.getenv("SPEAKER_LABELS") or "Speaker",
            min_speakers=number("MIN_SPEAKERS"),
            max_speakers=number("MAX_SPEAKERS"),
            engine_options=(
                {"apple_gpu": True}
                if (os.getenv("WHISPER_APPLE_GPU") or "").strip().lower() in ("1", "true", "yes")
                else {}
            ),
        )

    @property
    def diarization_enabled(self) -> bool:
        """True when the pipeline should run speaker diarization."""
        return self.mode == MODE_DIARIZE

    @property
    def asr_spec(self) -> catalog.ModelSpec:
        return catalog.get(self.asr_model, catalog.ASR)

    @property
    def diarization_spec(self) -> catalog.ModelSpec:
        return catalog.get(self.diarization_model, catalog.DIARIZATION)

    def effective_output_format(self) -> str:
        """Output format to use: the configured one, or the mode's default."""
        if self.output_format:
            return self.output_format
        return MODE_OUTPUT_FORMATS.get(self.mode, ("srt",))[0]

    def validate(self) -> None:
        """Validate configuration settings.

        Only settings needed by the selected mode are checked: the speaker
        model is ignored unless mode is 'diarize'.
        """
        if self.mode not in PIPELINE_MODES:
            raise ValueError(
                f"Invalid pipeline mode: {self.mode}. " f"Valid modes: {', '.join(PIPELINE_MODES)}"
            )

        asr = self.asr_spec  # raises ValueError for an unknown model
        if self.diarization_enabled:
            self.diarization_spec

        if self.language and asr.languages and self.language not in asr.languages:
            raise ValueError(
                f"{asr.name} does not support the language '{self.language}'. "
                f"Supported: {', '.join(asr.languages)}."
            )

        for name in ("min_speakers", "max_speakers"):
            value = getattr(self, name)
            if value is not None and value < 1:
                raise ValueError(f"{name} must be at least 1")
        if (
            self.min_speakers is not None
            and self.max_speakers is not None
            and self.min_speakers > self.max_speakers
        ):
            raise ValueError("min_speakers cannot be larger than max_speakers")

        valid_formats = MODE_OUTPUT_FORMATS[self.mode]
        output_format = self.effective_output_format()
        if output_format not in valid_formats:
            hint = ""
            if self.mode == MODE_TRANSCRIBE:
                hint = (
                    f" Mode '{MODE_TRANSCRIBE}' produces plain text only; use mode "
                    f"'{MODE_TIMESTAMPS}' for subtitle/JSON output."
                )
            raise ValueError(
                f"Invalid output format '{output_format}' for mode '{self.mode}'. "
                f"Valid formats: {', '.join(valid_formats)}.{hint}"
            )
