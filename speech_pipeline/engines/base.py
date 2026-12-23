"""What every speech or speaker model has to provide.

The pipeline only talks to these two interfaces and these plain data types,
so swapping a model never touches the pipeline, the command line or the app.

* A :class:`Transcriber` turns audio into text with times.
* A :class:`Diarizer` turns audio into "who spoke when".
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional

from ..audio import Audio
from ..catalog import ModelSpec

# How precise the times of a transcript need to be.
TIMES_NONE = "none"  # plain text; segment times may be coarse
TIMES_SEGMENT = "segment"  # every segment has a start and an end
TIMES_WORD = "word"  # every word has a start and an end


class Cancelled(Exception):
    """The user stopped the job."""


@dataclass(frozen=True)
class Word:
    start: float
    end: float
    # Written so that joining the words of a segment gives its text: the word
    # carries its own leading space (" Hello", " world") or none ("你", "好").
    text: str
    probability: Optional[float] = None


@dataclass
class Segment:
    start: float
    end: float
    text: str
    words: List[Word] = field(default_factory=list)
    confidence: Optional[float] = None


@dataclass
class Transcript:
    segments: List[Segment]
    language: Optional[str] = None
    language_probability: Optional[float] = None


@dataclass(frozen=True)
class Turn:
    """One stretch of speech by one speaker."""

    start: float
    end: float
    speaker: str

    @property
    def duration(self) -> float:
        return self.end - self.start


@dataclass
class Diarization:
    turns: List[Turn]
    # The same turns with overlapping speech resolved to a single speaker.
    # Models that provide it give cleaner word-to-speaker matching.
    exclusive: Optional[List[Turn]] = None

    def for_alignment(self) -> List[Turn]:
        return self.exclusive if self.exclusive else self.turns


@dataclass
class RunContext:
    """Lets a long-running model call report progress and notice a cancel."""

    progress: Callable[[float], None] = lambda fraction: None
    cancelled: Callable[[], bool] = lambda: False

    def check(self) -> None:
        if self.cancelled():
            raise Cancelled()

    def report(self, fraction: float) -> None:
        self.progress(max(0.0, min(1.0, fraction)))


class Engine(ABC):
    """A model loaded from a folder onto a device."""

    def __init__(
        self,
        spec: ModelSpec,
        model_dir: Path,
        device: str,
        options: Optional[Mapping[str, Any]] = None,
    ):
        self.spec = spec
        self.model_dir = Path(model_dir)
        self.device = device
        # Settings an engine may understand; unknown ones are ignored. The
        # model's own defaults come first, the caller's choices override them.
        self.options: Dict[str, Any] = {**spec.options, **(options or {})}

    @abstractmethod
    def load(self) -> None:
        """Read the model from ``model_dir``. Must not use the network."""

    def close(self) -> None:
        """Release the model's memory."""

    @property
    def torch_device(self) -> str:
        """Where PyTorch runs. Only OpenVINO can use Intel graphics."""
        return "cpu" if self.device == "intel" else self.device

    @property
    def device_note(self) -> Optional[str]:
        """Set when the model cannot use the requested device."""
        if self.device == "intel":
            return f"{self.spec.name} runs on the processor: it does not use Intel graphics."
        return None


class Transcriber(Engine):
    @abstractmethod
    def transcribe(
        self,
        audio: Audio,
        *,
        language: Optional[str] = None,
        times: str = TIMES_SEGMENT,
        ctx: Optional[RunContext] = None,
    ) -> Transcript:
        """Transcribe ``audio``. Times are seconds from the start of ``audio``.

        ``language`` is a code such as ``"en"``, or None to detect it.
        """


class Diarizer(Engine):
    @abstractmethod
    def diarize(
        self,
        audio: Audio,
        *,
        min_speakers: Optional[int] = None,
        max_speakers: Optional[int] = None,
        ctx: Optional[RunContext] = None,
    ) -> Diarization:
        """Find who speaks when. Times are seconds from the start of ``audio``."""
