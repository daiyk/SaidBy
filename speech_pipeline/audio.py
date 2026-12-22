"""Decode any audio or video file to a mono waveform with PyAV.

PyAV's wheels contain their own FFmpeg libraries, so nothing has to be
installed on the machine. A file is decoded once, and the same array goes to
the speech model and to the speaker model.

Times always refer to the container's timeline: audio that starts late in a
video is padded with silence, so a transcript lines up with the picture.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional, Union

import numpy as np

logger = logging.getLogger(__name__)

SAMPLE_RATE = 16000

AUDIO_EXTENSIONS = frozenset(
    {".wav", ".mp3", ".flac", ".ogg", ".opus", ".aac", ".m4a", ".wma", ".aiff", ".aif"}
)
VIDEO_EXTENSIONS = frozenset({".mp4", ".mkv", ".mov", ".avi", ".webm", ".m4v", ".wmv", ".flv"})
MEDIA_EXTENSIONS = AUDIO_EXTENSIONS | VIDEO_EXTENSIONS

# A hole in the audio track shorter than this is left alone: timestamps of
# compressed audio jitter by a few milliseconds.
_GAP_SECONDS = 0.1

PathLike = Union[str, Path]


@dataclass(frozen=True)
class MediaInfo:
    """What a file contains, read from its header only."""

    duration: float  # seconds; 0.0 when the container does not say
    audio_streams: int
    has_video: bool
    codec: str
    sample_rate: int
    channels: int


@dataclass
class Audio:
    """Mono float32 samples in [-1, 1]."""

    samples: np.ndarray
    sample_rate: int = SAMPLE_RATE
    # Where samples[0] lies on the source's timeline, in seconds.
    offset: float = 0.0

    @property
    def duration(self) -> float:
        return len(self.samples) / self.sample_rate

    def slice(self, start: float, end: float) -> "Audio":
        """The part between two times measured from the start of this audio."""
        first = max(0, round(start * self.sample_rate))
        last = min(len(self.samples), round(end * self.sample_rate))
        return Audio(self.samples[first:last], self.sample_rate, self.offset + start)


def validate_media_path(path: PathLike) -> Path:
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Media file not found: {path}")
    if path.suffix.lower() not in MEDIA_EXTENSIONS:
        raise ValueError(f"Unsupported media extension: {path.suffix or '(none)'}")
    return path


def validate_clip(start: float, duration: Optional[float]) -> None:
    if not math.isfinite(start) or start < 0:
        raise ValueError("Clip start must be a finite number of seconds >= 0")
    if duration is not None and (not math.isfinite(duration) or duration <= 0):
        raise ValueError("Clip duration must be a finite number of seconds > 0")


def _open(path: Path):
    import av

    try:
        return av.open(str(path))
    except (av.FFmpegError, OSError, ValueError) as exc:
        raise ValueError(f"Cannot read media '{path}': {exc}") from exc


def _container_duration(container) -> float:
    import av

    if container.duration:
        return max(0.0, container.duration / av.time_base)
    best = 0.0
    for stream in container.streams:
        if stream.duration and stream.time_base:
            best = max(best, float(stream.duration * stream.time_base))
    return best


def probe(path: PathLike) -> MediaInfo:
    """Read a file's header. Fast: nothing is decoded."""
    path = validate_media_path(path)
    with _open(path) as container:
        streams = container.streams.audio
        if not streams:
            raise ValueError(f"Cannot read media '{path}': No audio track found")
        first = streams[0]
        return MediaInfo(
            duration=_container_duration(container),
            audio_streams=len(streams),
            has_video=bool(container.streams.video),
            codec=first.codec_context.name or "",
            sample_rate=first.codec_context.sample_rate or 0,
            channels=first.codec_context.channels or 0,
        )


def decode(
    path: PathLike,
    *,
    start: float = 0.0,
    duration: Optional[float] = None,
    sample_rate: int = SAMPLE_RATE,
    progress: Optional[Callable[[float], None]] = None,
    cancelled: Optional[Callable[[], bool]] = None,
) -> Audio:
    """Decode the first audio track, or only ``[start, start + duration)`` of it.

    The returned audio's ``offset`` is ``start``, so callers can map results
    back onto the original timeline.
    """
    import av

    path = validate_media_path(path)
    validate_clip(start, duration)
    stop = None if duration is None else start + duration

    with _open(path) as container:
        if not container.streams.audio:
            raise ValueError(f"Cannot read media '{path}': No audio track found")
        stream = container.streams.audio[0]
        total = _container_duration(container)
        origin = (container.start_time or 0) / av.time_base
        resampler = av.AudioResampler(format="flt", layout="mono", rate=sample_rate)

        chunks: list[np.ndarray] = []
        written = 0  # samples so far, silence padding included
        reached_end = True

        def pad_to(seconds: float) -> None:
            nonlocal written
            missing = round(seconds * sample_rate) - written
            if missing > 0:
                chunks.append(np.zeros(missing, dtype=np.float32))
                written += missing

        def keep(frames) -> None:
            nonlocal written
            for out in frames:
                data = out.to_ndarray().reshape(-1)
                chunks.append(data.astype(np.float32, copy=False))
                written += len(data)

        try:
            for index, frame in enumerate(container.decode(stream)):
                if frame.pts is not None and frame.time_base is not None:
                    at = float(frame.pts * frame.time_base) - origin
                    # Late start, or a hole in the track: keep the timeline.
                    if written == 0:
                        pad_to(max(0.0, at))
                    elif at - written / sample_rate > _GAP_SECONDS:
                        pad_to(at)
                keep(resampler.resample(frame))
                if stop is not None and written / sample_rate >= stop:
                    reached_end = False
                    break
                if index % 256 == 0:
                    if cancelled is not None and cancelled():
                        raise InterruptedError("Decoding was cancelled")
                    if progress is not None and total > 0:
                        progress(min(1.0, written / sample_rate / total))
            keep(resampler.resample(None))
        except av.FFmpegError as exc:
            raise ValueError(f"Cannot decode audio from '{path}': {exc}") from exc

        # A video can outlast its audio track; keep the full timeline.
        if reached_end and container.streams.video and total > 0:
            pad_to(total)

    samples = np.concatenate(chunks) if chunks else np.zeros(0, dtype=np.float32)
    if len(samples) == 0:
        raise ValueError(f"Cannot decode audio from '{path}': the audio track is empty")

    first = round(start * sample_rate)
    if first >= len(samples):
        raise ValueError(
            f"Clip start {start:g}s is beyond the end of the media "
            f"({len(samples) / sample_rate:.2f}s)"
        )
    last = len(samples) if stop is None else min(len(samples), round(stop * sample_rate))
    if progress is not None:
        progress(1.0)
    return Audio(np.ascontiguousarray(samples[first:last]), sample_rate, start)


def split_at_quiet_points(
    samples: np.ndarray,
    sample_rate: int,
    max_seconds: float,
    search_seconds: float = 5.0,
    frame_seconds: float = 0.1,
) -> list[tuple[int, int]]:
    """Cut long audio into pieces of at most ``max_seconds``, as sample ranges.

    Each cut is placed in the quietest moment of the last ``search_seconds``
    of a piece, so that words are rarely cut in half. For models that only
    take short inputs.
    """
    total = len(samples)
    size = max(1, int(max_seconds * sample_rate))
    search = min(size, max(1, int(search_seconds * sample_rate)))
    frame = max(1, int(frame_seconds * sample_rate))
    pieces: list[tuple[int, int]] = []
    start = 0
    while total - start > size:
        low = start + size - search
        window = samples[low : start + size]
        count = len(window) // frame
        if count == 0:
            cut = start + size
        else:
            frames = window[: count * frame].reshape(count, frame).astype(np.float64)
            quietest = int((frames * frames).mean(axis=1).argmin())
            cut = low + quietest * frame + frame // 2
        cut = max(start + 1, min(cut, total))
        pieces.append((start, cut))
        start = cut
    if total > start:
        pieces.append((start, total))
    return pieces


def write_m4a(audio: Audio, path: PathLike, bit_rate: int = 40000) -> Path:
    """Save audio as a small AAC file that any browser can play and seek in."""
    import av

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    # faststart puts the index first, so playback can begin before the whole
    # file is read.
    with av.open(str(path), "w", format="mp4", options={"movflags": "faststart"}) as out:
        stream = out.add_stream("aac", rate=audio.sample_rate, layout="mono")
        stream.codec_context.bit_rate = bit_rate
        fifo = av.AudioFifo()
        frame = av.AudioFrame.from_ndarray(
            np.ascontiguousarray(audio.samples[None, :], dtype=np.float32),
            format="fltp",
            layout="mono",
        )
        frame.sample_rate = audio.sample_rate
        fifo.write(frame)
        position = 0
        while fifo.samples:
            # The AAC encoder takes frames of exactly 1024 samples, bar the last.
            chunk = fifo.read(min(1024, fifo.samples))
            chunk.pts = position
            position += chunk.samples
            for packet in stream.encode(chunk):
                out.mux(packet)
        for packet in stream.encode(None):
            out.mux(packet)
    return path
