"""Data models for the speech pipeline."""

import json
from dataclasses import dataclass
from typing import List, Dict, Any, Optional


@dataclass
class SpeakerSegment:
    """Represents a segment of audio with speaker and timing information."""
    
    start: float  # Start time in seconds
    end: float    # End time in seconds
    speaker: Optional[str]  # Speaker identifier (None when diarization is disabled)
    text: Optional[str] = None  # Transcribed text
    confidence: Optional[float] = None  # Confidence score
    audio_data: Optional[Any] = None  # Audio data for the segment
    
    @property
    def duration(self) -> float:
        """Duration of the segment in seconds."""
        return self.end - self.start
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert segment to dictionary."""
        return {
            "start": self.start,
            "end": self.end,
            "speaker": self.speaker,
            "text": self.text,
            "confidence": self.confidence,
            "duration": self.duration
        }


@dataclass
class TranscriptionResult:
    """Contains the complete transcription result (speakers empty without diarization)."""
    
    segments: List[SpeakerSegment]
    total_duration: float
    speakers: List[str]
    # Language of the speech as a code such as "en", when the model reports it
    language: Optional[str] = None
    language_probability: Optional[float] = None

    def to_srt(self) -> str:
        """Convert result to SRT subtitle format."""
        srt_content = []
        
        for i, segment in enumerate(self.segments, 1):
            if not segment.text:
                continue
                
            start_time = self._seconds_to_srt_time(segment.start)
            end_time = self._seconds_to_srt_time(segment.end)
            
            srt_content.append(f"{i}")
            srt_content.append(f"{start_time} --> {end_time}")
            srt_content.append(self._caption_text(segment))
            srt_content.append("")
        
        return "\n".join(srt_content)
    
    def to_vtt(self) -> str:
        """Convert result to WebVTT format."""
        vtt_content = ["WEBVTT", ""]
        
        for segment in self.segments:
            if not segment.text:
                continue
                
            start_time = self._seconds_to_vtt_time(segment.start)
            end_time = self._seconds_to_vtt_time(segment.end)
            
            vtt_content.append(f"{start_time} --> {end_time}")
            vtt_content.append(self._caption_text(segment))
            vtt_content.append("")
        
        return "\n".join(vtt_content)
    
    def to_txt(self) -> str:
        """Convert result to plain text, one segment per line (no timestamps)."""
        lines = [self._caption_text(s) for s in self.segments if s.text]
        return "\n".join(lines) + ("\n" if lines else "")

    def to_qda(self) -> str:
        """Paragraphs starting with ``[hh:mm:ss]``, for MAXQDA and ATLAS.ti.

        Both list this among the timestamps they recognise in text files, and
        turn it into links that play the recording from there.
        """
        lines = [
            f"[{self._whole_seconds(s.start)}] {self._caption_text(s)}"
            for s in self.segments
            if s.text
        ]
        return "\n\n".join(lines) + ("\n" if lines else "")

    def to_nvivo(self) -> str:
        """Tab-separated lines for NVivo: timespan, speaker (if known), text.

        The column order is that of NVivo's own transcription service, and
        every line has the same number of tabs, as NVivo requires.
        """
        lines = []
        for segment in self.segments:
            if not segment.text:
                continue
            fields = [f"{self._tenths(segment.start)}-{self._tenths(segment.end)}"]
            if self.speakers:
                fields.append(segment.speaker or "")
            fields.append(segment.text)
            lines.append("\t".join(" ".join(field.split()) for field in fields))
        return "\n".join(lines) + ("\n" if lines else "")

    def to_json(self, indent: int = 2) -> str:
        """Convert result to JSON format."""
        data = {
            "total_duration": self.total_duration,
            "language": self.language,
            "speakers": self.speakers,
            "segments": [segment.to_dict() for segment in self.segments]
        }
        # Keep non-English text readable instead of \uXXXX escapes.
        return json.dumps(data, indent=indent, ensure_ascii=False)
    
    def get_speaker_stats(self) -> Dict[str, Dict[str, Any]]:
        """Get statistics for each speaker."""
        stats = {}
        
        for speaker in self.speakers:
            speaker_segments = [s for s in self.segments if s.speaker == speaker]
            total_time = sum(s.duration for s in speaker_segments)
            word_count = sum(len(s.text.split()) if s.text else 0 for s in speaker_segments)
            
            stats[speaker] = {
                "total_time": total_time,
                "percentage": (total_time / self.total_duration) * 100 if self.total_duration else 0.0,
                "segments_count": len(speaker_segments),
                "word_count": word_count,
                "average_confidence": sum(s.confidence for s in speaker_segments if s.confidence) / len(speaker_segments) if speaker_segments else 0
            }
        
        return stats
    
    @staticmethod
    def _caption_text(segment: SpeakerSegment) -> str:
        """Caption line for a segment, prefixed with the speaker when known."""
        if segment.speaker:
            return f"{segment.speaker}: {segment.text}"
        return segment.text or ""

    @staticmethod
    def _clock(seconds: float, separator: str) -> str:
        # Round to whole milliseconds first: 1.9 is stored as 1.8999..., which
        # would otherwise be written as 899 ms.
        total_ms = max(0, round(seconds * 1000))
        hours, rest = divmod(total_ms, 3_600_000)
        minutes, rest = divmod(rest, 60_000)
        whole, milliseconds = divmod(rest, 1000)
        return f"{hours:02d}:{minutes:02d}:{whole:02d}{separator}{milliseconds:03d}"

    @classmethod
    def _whole_seconds(cls, seconds: float) -> str:
        """hh:mm:ss, rounded down so that playback starts before the words."""
        return cls._clock(int(max(0.0, seconds) + 0.0005), ".")[:8]

    @classmethod
    def _tenths(cls, seconds: float) -> str:
        """hh:mm:ss.t, the precision NVivo works with."""
        return cls._clock(round(seconds, 1), ".")[:10]

    @classmethod
    def _seconds_to_srt_time(cls, seconds: float) -> str:
        """Convert seconds to SRT time format (HH:MM:SS,mmm)."""
        return cls._clock(seconds, ",")

    @classmethod
    def _seconds_to_vtt_time(cls, seconds: float) -> str:
        """Convert seconds to WebVTT time format (HH:MM:SS.mmm)."""
        return cls._clock(seconds, ".")
