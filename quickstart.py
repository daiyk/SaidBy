"""Quick start.

    uv run python quickstart.py               open the desktop app
    uv run python quickstart.py talk.mp4      transcribe one file from the terminal

With a file, this is the same as ``speech-pipeline process``: add ``--mode
transcribe`` or ``--mode timestamps`` to skip speaker labels, ``-f`` and
``-o`` to choose the format and the output file.
"""

from __future__ import annotations

import sys
from pathlib import Path

# Lets the script run from a fresh checkout without installing the package.
sys.path.insert(0, str(Path(__file__).resolve().parent))


def main() -> None:
    arguments = sys.argv[1:]
    if not arguments:
        from speech_app.__main__ import main as run_app

        sys.exit(run_app([]))

    from speech_pipeline.cli import cli

    cli(["process", *arguments])


if __name__ == "__main__":
    main()
