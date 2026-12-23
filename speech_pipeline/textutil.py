"""Small text helpers shared by the engines and the speaker alignment."""

from __future__ import annotations

from typing import Iterable, List, Optional

from .engines.base import Segment, Word

SENTENCE_ENDINGS = (".", "?", "!", "。", "？", "！", "…")
_CLOSERS = "\"'”’)]}»」』"


def is_cjk(char: str) -> bool:
    """True for characters of scripts written without spaces between words."""
    if not char:
        return False
    code = ord(char[0])
    return (
        0x3040 <= code <= 0x30FF  # hiragana, katakana
        or 0x3400 <= code <= 0x4DBF  # CJK extension A
        or 0x4E00 <= code <= 0x9FFF  # CJK unified ideographs
        or 0xF900 <= code <= 0xFAFF  # CJK compatibility ideographs
        or 0x3000 <= code <= 0x303F  # CJK punctuation
        or 0xFF00 <= code <= 0xFFEF  # full-width forms
    )


def mostly_cjk(text: str) -> bool:
    letters = [c for c in text if not c.isspace()]
    return bool(letters) and sum(is_cjk(c) for c in letters) * 2 > len(letters)


def join_text(parts: Iterable[str]) -> str:
    """Concatenate fragments that carry their own leading space.

    A space between two fragments is dropped when both sides are CJK, so
    Chinese and Japanese text is not broken up by spaces.
    """
    out = ""
    for part in parts:
        if not part:
            continue
        if out and part[0].isspace() and is_cjk(out[-1]) and is_cjk(part.lstrip()[:1]):
            part = part.lstrip()
        out += part
    return out.strip()


def ends_sentence(text: str) -> bool:
    stripped = text.rstrip().rstrip(_CLOSERS)
    return stripped.endswith(SENTENCE_ENDINGS)


def words_to_segments(
    words: List[Word],
    *,
    max_seconds: float = 15.0,
    max_gap: float = 1.5,
) -> List[Segment]:
    """Group timed words into sentence-sized segments.

    A segment ends after sentence punctuation, before a long pause, or once it
    would run longer than ``max_seconds``.
    """
    segments: List[Segment] = []
    current: List[Word] = []

    def flush() -> None:
        if not current:
            return
        text = join_text(w.text for w in current)
        if text:
            probabilities = [w.probability for w in current if w.probability is not None]
            segments.append(
                Segment(
                    start=current[0].start,
                    end=max(w.end for w in current),
                    text=text,
                    words=list(current),
                    confidence=(sum(probabilities) / len(probabilities) if probabilities else None),
                )
            )
        current.clear()

    previous: Optional[Word] = None
    for word in words:
        if current and previous is not None:
            too_long = word.end - current[0].start > max_seconds
            if word.start - previous.end > max_gap or too_long:
                flush()
        current.append(word)
        if ends_sentence(word.text):
            flush()
        previous = word
    flush()
    return segments
