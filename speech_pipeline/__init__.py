"""Offline speech recognition and speaker diarization."""

# Must stay the first statement: it switches off usage tracking and network
# access before any library that reads those switches is imported.
from . import privacy as _privacy

_privacy.apply()

from .config import Config  # noqa: E402
from .models import SpeakerSegment, TranscriptionResult  # noqa: E402
from .pipeline import SpeechPipeline  # noqa: E402

__version__ = "0.2.0"
__all__ = ["SpeechPipeline", "TranscriptionResult", "SpeakerSegment", "Config"]
