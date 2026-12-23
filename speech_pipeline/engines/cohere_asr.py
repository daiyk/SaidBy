"""Cohere Transcribe 2 (and Nano) through transformers.

The model takes at most about 30 seconds at a time and produces the text and
the word times from the same pass. Long recordings are cut at quiet moments
here, a few pieces per batch, so memory use does not grow with the length of
the recording.
"""

from __future__ import annotations

from typing import Any, List, Optional, Sequence, Tuple

from ..audio import Audio, split_at_quiet_points
from ..textutil import mostly_cjk, words_to_segments
from .base import TIMES_NONE, RunContext, Segment, Transcriber, Transcript, Word

_NO_SPACE_LANGUAGES = {"ja", "zh"}
_BATCH_SIZE = {"cuda": 8, "mps": 4, "cpu": 2}
# Pieces shorter than this hold nothing to transcribe.
_MIN_PIECE_SECONDS = 0.2


def _next_stretch(text: str, cursor: int, length: int, spaced: bool) -> Optional[Tuple[int, int]]:
    """Where the next word of ``text`` lies from ``cursor`` on, punctuation skipped."""
    start = cursor
    while start < len(text) and not text[start].isalnum():
        start += 1
    if start >= len(text):
        return None
    if not spaced:
        return start, min(len(text), start + max(1, length))
    end = start
    while end < len(text) and not text[end].isspace():
        end += 1
    return start, end


def attach_words(text: str, timed: Sequence[Tuple[str, float, float]], spaced: bool) -> List[Word]:
    """Turn the aligner's words into :class:`Word` objects that rebuild ``text``.

    The aligner leaves out what it cannot time, such as punctuation standing on
    its own (always the case in Chinese and Japanese), and it works on
    normalised text, so a word can come back spelled differently. Walking
    through the transcript puts the missing characters back onto the
    neighbouring words and keeps the transcript's own spelling.
    """
    words: List[Word] = []
    cursor = 0
    for raw, start, end in timed:
        token = raw.strip()
        if not token:
            continue
        found = text.find(token, cursor)
        if found >= 0 and any(c.isalnum() for c in text[cursor:found]):
            # That match is a later word: this one was respelled by the aligner.
            found = -1
        if found < 0:
            stretch = _next_stretch(text, cursor, len(token), spaced)
            if stretch is not None:
                found, token = stretch[0], text[stretch[0] : stretch[1]]
        if found < 0:
            # The transcript has no more words; keep the aligner's.
            skipped, lead = "", " " if spaced and words else ""
        else:
            between = text[cursor:found]
            skipped = between.rstrip()
            lead = between[len(skipped) :]
            cursor = found + len(token)
        if skipped:
            if words:
                last = words[-1]
                words[-1] = Word(last.start, last.end, last.text + skipped, last.probability)
            else:
                lead = ""
                token = skipped.lstrip() + (" " if spaced else "") + token
        words.append(Word(float(start), float(end), lead + token))
    tail = text[cursor:].rstrip()
    if words and tail:
        last = words[-1]
        words[-1] = Word(last.start, last.end, last.text + tail, last.probability)
    return words


class CohereTranscriber(Transcriber):
    def __init__(self, *args: Any, **kwargs: Any):
        super().__init__(*args, **kwargs)
        self._model: Any = None
        self._processor: Any = None
        self._window = 29.5

    def load(self) -> None:
        import torch
        from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor

        folder = str(self.model_dir)
        # The weights are stored as bfloat16, which only NVIDIA cards run well.
        # float16 is not an option: the model's normalisation constants
        # underflow in it.
        dtype = torch.bfloat16 if self.torch_device == "cuda" else torch.float32
        self._processor = AutoProcessor.from_pretrained(folder, local_files_only=True)
        model = AutoModelForSpeechSeq2Seq.from_pretrained(
            folder, local_files_only=True, dtype=dtype
        )
        self._model = model.to(self.torch_device).eval()

        extractor = self._processor.feature_extractor
        # Longer inputs would be split again by the processor, into one batch
        # as large as the recording.
        limit = float(extractor.max_audio_clip_s) - float(extractor.overlap_chunk_second)
        self._window = max(5.0, limit - 0.5)

    def close(self) -> None:
        self._model = None
        self._processor = None

    def transcribe(
        self,
        audio: Audio,
        *,
        language: Optional[str] = None,
        times: str = "segment",
        ctx: Optional[RunContext] = None,
    ) -> Transcript:
        import torch

        if self._model is None or self._processor is None:
            raise RuntimeError("Cohere Transcribe model not loaded")
        ctx = ctx or RunContext()
        if language is not None and self.spec.languages and language not in self.spec.languages:
            raise ValueError(
                f"{self.spec.name} does not support the language '{language}'. "
                f"Supported: {', '.join(self.spec.languages)}. Use a Whisper model instead."
            )

        rate = audio.sample_rate
        mode = self.options.get("transcript_mode", "verbatim")
        pieces = [
            (first, last)
            for first, last in split_at_quiet_points(audio.samples, rate, self._window)
            if (last - first) / rate >= _MIN_PIECE_SECONDS
        ]
        batch_size = _BATCH_SIZE.get(self.torch_device, 2)
        want_times = times != TIMES_NONE
        segments: List[Segment] = []

        for index in range(0, len(pieces), batch_size):
            ctx.check()
            batch = pieces[index : index + batch_size]
            clips = [audio.samples[first:last] for first, last in batch]
            inputs = self._processor.apply_transcription_request(
                clips, language=language, transcript_mode=mode
            )
            attention_mask = inputs["attention_mask"]
            inputs = inputs.to(self._model.device, dtype=self._model.dtype)
            with torch.inference_mode():
                if want_times:
                    output = self._model.generate(**inputs, return_alignment_logits=True)
                    sequences = output.sequences
                else:
                    sequences = self._model.generate(**inputs)
            texts = self._processor.decode(sequences, skip_special_tokens=True)
            if isinstance(texts, str):
                texts = [texts]

            aligned: List[Optional[dict]] = [None] * len(texts)
            if want_times:
                aligned = self._processor.align_word_timestamps(
                    list(texts), output.alignment_logits, attention_mask, language=language
                )

            for (first, last), text, timing in zip(batch, texts, aligned):
                text = (text or "").strip()
                if not text:
                    continue
                offset = first / rate
                spaced = not (
                    language in _NO_SPACE_LANGUAGES or (language is None and mostly_cjk(text))
                )
                words: List[Word] = []
                if timing and timing.get("chunks"):
                    timed = [
                        (w["text"], offset + w["timestamp"][0], offset + w["timestamp"][1])
                        for w in timing["chunks"]
                    ]
                    words = attach_words(text, timed, spaced)
                if words:
                    # Each piece starts mid-speech only by accident, so a piece
                    # boundary is also a segment boundary.
                    words[0] = Word(
                        words[0].start,
                        words[0].end,
                        (" " if spaced else "") + words[0].text.lstrip(),
                    )
                    segments.extend(words_to_segments(words))
                else:
                    segments.append(Segment(offset, last / rate, text))
            ctx.report(batch[-1][1] / max(1, len(audio.samples)))

        ctx.report(1.0)
        # With automatic detection the model does not say which language it heard.
        return Transcript(segments, language=language)
