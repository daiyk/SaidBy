"""Write results to files."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Union

from .engines.base import Turn
from .models import TranscriptionResult

logger = logging.getLogger(__name__)

TRANSCRIPT_FORMATS = ("txt", "srt", "vtt", "json", "maxqda", "nvivo")
# Formats whose file extension is not their name. They get a tag in the file
# name too, so that they do not overwrite the plain text of the same recording.
_TAGGED_TEXT = {"maxqda": "_maxqda", "nvivo": "_nvivo"}
DIARIZATION_FORMATS = ("txt", "rttm", "json")

PathLike = Union[str, Path]


def file_extension(output_format: str) -> str:
    """``.srt`` for ``srt``; the formats for research software are ``.txt``."""
    name = output_format.lower()
    return ".txt" if name in _TAGGED_TEXT else f".{name}"


def file_name(stem: str, output_format: str) -> str:
    """Name for a transcript of the recording ``stem``, such as ``talk.srt``."""
    name = output_format.lower()
    return f"{stem}{_TAGGED_TEXT.get(name, '')}{file_extension(name)}"


def render(result: TranscriptionResult, output_format: str) -> str:
    """The transcript as text in one of ``TRANSCRIPT_FORMATS``."""
    renderers = {
        "txt": result.to_txt,
        "srt": result.to_srt,
        "vtt": result.to_vtt,
        "json": result.to_json,
        "maxqda": result.to_qda,
        "nvivo": result.to_nvivo,
    }
    name = output_format.lower()
    if name not in renderers:
        raise ValueError(f"Unsupported output format: {name}")
    return renderers[name]()


def save_result(result: TranscriptionResult, output_path: PathLike, output_format: str) -> Path:
    """Save a transcript, fixing the file extension to match the format."""
    name = output_format.lower()
    content = render(result, name)
    path = Path(output_path)
    if path.suffix.lower() != file_extension(name):
        path = path.with_suffix(file_extension(name))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")
    logger.info("Results saved to: %s", path)
    return path


def save_diarization(
    turns: Sequence[Turn],
    source_name: str,
    output_path: PathLike,
    fmt: str = "rttm",
    time_offset: float = 0.0,
) -> Path:
    """Save the raw "who spoke when" of the speaker model.

    Formats: ``rttm`` (the standard for diarization tools), ``json`` (a list of
    ``{start, end, duration, speaker}``) and ``txt`` (one readable line each).
    """
    fmt = fmt.lower()
    if fmt not in DIARIZATION_FORMATS:
        raise ValueError(f"Unsupported diarization output format: {fmt}")
    path = Path(output_path)
    if path.suffix.lower() != f".{fmt}":
        path = path.with_suffix(f".{fmt}")
    path.parent.mkdir(parents=True, exist_ok=True)

    rows: List[Dict[str, Union[float, str]]] = [
        {
            "start": turn.start + time_offset,
            "end": turn.end + time_offset,
            "duration": turn.duration,
            "speaker": turn.speaker,
        }
        for turn in turns
    ]
    if fmt == "rttm":
        # SPEAKER <file> 1 <start> <duration> <NA> <NA> <speaker> <NA> <NA>
        file_id = Path(source_name).stem
        text = "".join(
            f"SPEAKER {file_id} 1 {row['start']:.3f} {row['duration']:.3f} "
            f"<NA> <NA> {row['speaker']} <NA> <NA>\n"
            for row in rows
        )
    elif fmt == "json":
        text = json.dumps(rows, ensure_ascii=False, indent=2)
    else:
        text = "".join(f"[{row['start']:.2f}-{row['end']:.2f}] {row['speaker']}\n" for row in rows)
    path.write_text(text, encoding="utf-8")
    logger.info("Diarization saved to: %s", path)
    return path


def default_output_path(
    source: PathLike, output_format: str, folder: Optional[PathLike] = None
) -> Path:
    """The transcript's file for ``source``, next to the source or inside ``folder``."""
    source = Path(source)
    directory = Path(folder) if folder else source.parent
    return directory / file_name(source.stem, output_format)
