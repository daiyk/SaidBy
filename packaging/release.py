"""Check that the source is ready to be released under a tag, and print its notes.

    python packaging/release.py v0.3.0
    python packaging/release.py --version     only the version in the code

The tag, the version in the code and in pyproject.toml, and the newest entry of
CHANGELOG.md have to agree. The notes go to standard output; GitHub and the
app's update window show them.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TAG = re.compile(r"v(0|[1-9]\d*)\.(0|[1-9]\d*)\.(0|[1-9]\d*)")
HEADING = re.compile(r"^## (v\S+) — \d{4}-\d{2}-\d{2}[ \t]*$", re.MULTILINE)


class ReleaseError(RuntimeError):
    pass


def _find(root: Path, file: str, name: str) -> str:
    # Read as text, so that any Python can run this without the app's libraries.
    text = (root / file).read_text(encoding="utf-8")
    match = re.search(rf'^{name} = "([^"]+)"$', text, re.MULTILINE)
    if match is None:
        raise ReleaseError(f"{file} has no {name}.")
    return match.group(1)


def code_version(root: Path = ROOT) -> str:
    return _find(root, "speech_pipeline/__init__.py", "__version__")


def release_notes(tag: str, root: Path = ROOT) -> str:
    if not TAG.fullmatch(tag):
        raise ReleaseError(f"'{tag}' is not a release tag. Use the form v1.2.3.")
    version = tag[1:]
    for place, found in (
        ("speech_pipeline/__init__.py", code_version(root)),
        ("pyproject.toml", _find(root, "pyproject.toml", "version")),
    ):
        if found != version:
            raise ReleaseError(f"The tag is {tag}, but {place} says {found}.")
    parts = HEADING.split((root / "CHANGELOG.md").read_text(encoding="utf-8"))
    entries = list(zip(parts[1::2], parts[2::2]))
    if not entries or entries[0][0] != tag:
        raise ReleaseError(f"CHANGELOG.md must start with an entry '## {tag} — YYYY-MM-DD'.")
    notes = entries[0][1].strip()
    if not notes:
        raise ReleaseError(f"The CHANGELOG.md entry for {tag} is empty.")
    return notes


def main() -> int:
    if len(sys.argv) != 2:
        print(__doc__, file=sys.stderr)
        return 2
    try:
        if sys.argv[1] == "--version":
            print(code_version())
        else:
            print(release_notes(sys.argv[1]))
    except ReleaseError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
