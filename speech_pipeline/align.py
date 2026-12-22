"""Give every word a speaker, then regroup the words into speaker segments.

Works on the plain data types of ``engines.base``, so it is the same for any
speech model combined with any speaker model.
"""

from __future__ import annotations

from bisect import bisect_left, bisect_right
from collections import defaultdict
from typing import Dict, List, Optional, Sequence

from .engines.base import Diarization, Segment, Turn
from .models import SpeakerSegment
from .textutil import ends_sentence, join_text

UNKNOWN = "Unknown"

# A word in a gap between turns goes to the nearest turn, if one is this close.
NEAREST_TURN_SECONDS = 3.0

# What counts as a slip of the speaker model rather than a real interjection:
# at most this many words, this short, and with no pause around them.
FLIP_MAX_WORDS = 2
FLIP_MAX_SECONDS = 1.0
FLIP_MAX_PAUSE = 0.7


class TurnIndex:
    """Answers "who speaks most between these two times"."""

    def __init__(self, turns: Sequence[Turn]):
        self._turns = sorted(turns, key=lambda t: (t.start, t.end))
        self._starts = [t.start for t in self._turns]
        # Latest end among the turns up to each position: turns may overlap, so
        # this is what bounds how far back a lookup has to go.
        self._reach: List[float] = []
        latest = float("-inf")
        for turn in self._turns:
            latest = max(latest, turn.end)
            self._reach.append(latest)

    def _candidates(self, start: float, end: float) -> List[Turn]:
        last = bisect_right(self._starts, end)
        first = bisect_left(self._reach, start, 0, last)
        return self._turns[first:last]

    def dominant(self, start: float, end: float) -> str:
        """Speaker with the most speech in ``[start, end]``, or ``UNKNOWN``."""
        durations: Dict[str, float] = defaultdict(float)
        candidates = self._candidates(start, end)
        for turn in candidates:
            overlap = min(end, turn.end) - max(start, turn.start)
            if overlap > 0:
                durations[turn.speaker] += overlap
        if not durations:
            # A word with no length still falls inside somebody's turn.
            if end <= start:
                for turn in candidates:
                    if turn.start <= start <= turn.end:
                        return turn.speaker
            return UNKNOWN
        return max(durations.items(), key=lambda item: item[1])[0]

    def nearest(self, start: float, end: float, limit: float) -> str:
        """Speaker of the turn closest to ``[start, end]``, or ``UNKNOWN``
        when there is none within ``limit`` seconds."""
        best, distance = UNKNOWN, limit
        for turn in self._candidates(start - limit, end + limit):
            gap = max(turn.start - end, start - turn.end, 0.0)
            if gap < distance or (gap == distance and best == UNKNOWN):
                best, distance = turn.speaker, gap
        return best

    def speaker(self, start: float, end: float) -> str:
        """Who says a word spoken from ``start`` to ``end``."""
        found = self.dominant(start, end)
        return self.nearest(start, end, NEAREST_TURN_SECONDS) if found == UNKNOWN else found


def smooth_flips(tokens: List[dict]) -> None:
    """Undo one- and two-word speaker changes inside a sentence, in place.

    Speaker models are off by a fraction of a second at a change of speaker,
    which leaves the first or last word of a sentence with the wrong person.
    Such a word goes to the speaker of most of its sentence. Interjections are
    left alone: they are sentences of their own, last longer, or stand between
    pauses.
    """
    sentence: List[dict] = []
    for token in tokens:
        sentence.append(token)
        # Without closing punctuation there is no telling where a sentence is.
        if ends_sentence(token["text"]):
            _smooth_sentence(sentence)
            sentence = []


def _smooth_sentence(sentence: List[dict]) -> None:
    counts: Dict[str, int] = defaultdict(int)
    for token in sentence:
        counts[token["speaker"]] += 1
    if len(counts) < 2:
        return
    main = max(counts, key=lambda speaker: counts[speaker])
    if main == UNKNOWN or counts[main] * 2 <= len(sentence):
        return

    first = 0
    while first < len(sentence):
        last = first
        while last + 1 < len(sentence) and (
            sentence[last + 1]["speaker"] == sentence[first]["speaker"]
        ):
            last += 1
        run = sentence[first : last + 1]
        if run[0]["speaker"] != main and len(run) <= FLIP_MAX_WORDS:
            before = sentence[first - 1] if first else None
            after = sentence[last + 1] if last + 1 < len(sentence) else None
            pauses = [run[0]["start"] - before["end"]] if before else []
            pauses += [after["start"] - run[-1]["end"]] if after else []
            short = run[-1]["end"] - run[0]["start"] <= FLIP_MAX_SECONDS
            if short and max(pauses) <= FLIP_MAX_PAUSE:
                for token in run:
                    token["speaker"] = main
        first = last + 1


def friendly_label(raw: str, mapping: Dict[str, str], prefix: str) -> str:
    """Rename a model's speaker label to ``"<prefix> <n>"``, numbered as they appear."""
    if raw == UNKNOWN:
        return UNKNOWN
    if raw not in mapping:
        mapping[raw] = f"{prefix} {len(mapping) + 1}"
    return mapping[raw]


def without_speakers(segments: Sequence[Segment]) -> List[SpeakerSegment]:
    """Transcript segments as result segments, with no speaker labels."""
    result = [
        SpeakerSegment(
            start=float(s.start),
            end=float(s.end),
            speaker=None,
            text=s.text,
            confidence=s.confidence,
        )
        for s in segments
    ]
    result.sort(key=lambda s: s.start)
    return result


def assign_speakers(
    segments: Sequence[Segment],
    diarization: Diarization,
    *,
    label_prefix: str = "Speaker",
    max_gap: float = 10.0,
    max_segment_seconds: Optional[float] = None,
) -> List[SpeakerSegment]:
    """Attribute each word to a speaker and regroup same-speaker words.

    1. Every word gets the speaker who talks most during it, or the nearest
       one if nobody does. A segment that has no word times is attributed as
       a whole.
    2. Stray words inside a sentence are given back to the sentence's speaker
       (see :func:`smooth_flips`).
    3. Consecutive words of one speaker form a segment, until the speaker
       changes or a pause longer than ``max_gap`` seconds.
    4. With ``max_segment_seconds``, a segment longer than that also ends at
       the next end of a sentence, which keeps long monologues readable.
    """
    index = TurnIndex(diarization.for_alignment())

    tokens: List[dict] = []
    for segment in segments:
        if segment.words:
            for word in segment.words:
                if not word.text.strip():
                    continue
                tokens.append(
                    {
                        "start": float(word.start),
                        "end": float(word.end),
                        "speaker": index.speaker(float(word.start), float(word.end)),
                        "text": word.text,
                        "prob": word.probability,
                    }
                )
        elif segment.text.strip():
            tokens.append(
                {
                    "start": float(segment.start),
                    "end": float(segment.end),
                    "speaker": index.speaker(float(segment.start), float(segment.end)),
                    "text": " " + segment.text.strip(),
                    "prob": segment.confidence,
                }
            )
    if not tokens:
        return []
    tokens.sort(key=lambda t: (t["start"], t["end"]))
    smooth_flips(tokens)

    grouped: List[SpeakerSegment] = []
    buffer: List[dict] = []

    def flush() -> None:
        if not buffer:
            return
        probabilities = [t["prob"] for t in buffer if t["prob"] is not None]
        grouped.append(
            SpeakerSegment(
                start=buffer[0]["start"],
                end=max(t["end"] for t in buffer),
                speaker=buffer[0]["speaker"],
                text=join_text(t["text"] for t in buffer) or None,
                confidence=(sum(probabilities) / len(probabilities) if probabilities else None),
            )
        )
        buffer.clear()

    for token in tokens:
        if buffer:
            previous = buffer[-1]
            too_long = (
                max_segment_seconds is not None
                and previous["end"] - buffer[0]["start"] >= max_segment_seconds
                and ends_sentence(previous["text"])
            )
            if (
                token["speaker"] != previous["speaker"]
                or token["start"] - previous["end"] > max_gap
                or too_long
            ):
                flush()
        buffer.append(token)
    flush()

    mapping: Dict[str, str] = {}
    for segment in grouped:
        segment.speaker = friendly_label(segment.speaker or UNKNOWN, mapping, label_prefix)
    grouped.sort(key=lambda s: s.start)
    return grouped
