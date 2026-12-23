"""Process every supported audio or video file in a folder."""

from collections import Counter
from pathlib import Path
from typing import List

from .audio import MEDIA_EXTENSIONS


def discover_inputs(directory: Path) -> List[Path]:
    return sorted(
        (
            p
            for p in directory.iterdir()
            if p.is_file() and p.suffix.lower() in MEDIA_EXTENSIONS
        ),
        key=lambda p: p.name.casefold(),
    )


def output_names(inputs: List[Path], output_format: str) -> List[str]:
    """Preserve unique stems and disambiguate collisions, including case variants."""
    counts = Counter(p.stem.casefold() for p in inputs)
    used = set()
    names = []
    for source in inputs:
        stem = source.stem if counts[source.stem.casefold()] == 1 else source.name
        candidate = f"{stem}.{output_format}"
        index = 2
        while candidate.casefold() in used:
            candidate = f"{stem}-{index}.{output_format}"
            index += 1
        used.add(candidate.casefold())
        names.append(candidate)
    return names
