"""Prepare the models that ship inside the app.

Put each model in its own folder under ``packaging/bundled_models/``: a git
clone of its Hugging Face repository, or a copy of a downloaded model. The
folder may be called by the model's id (``pyannote-community-1``) or by its
repository (``speaker-diarization-community-1``, with or without the owner in
front). This copies only the files the app needs to ``build/bundled_models/``,
where the PyInstaller recipe picks them up. Everything else stays out of the
app, notably a clone's ``.git`` folder, which can hold access credentials.
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path
from typing import List, Optional

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from speech_pipeline import catalog  # noqa: E402
from speech_pipeline.store import matches  # noqa: E402

SOURCE = ROOT / "packaging" / "bundled_models"
TARGET = ROOT / "build" / "bundled_models"
# Texts that credit the authors travel with the model.
CREDITS = ("README*", "LICENSE*", "*/README*", "*/LICENSE*")


class BundleError(RuntimeError):
    pass


def model_for(folder: str) -> Optional[catalog.ModelSpec]:
    """The catalogue model a folder name stands for."""
    name = folder.lower()
    for spec in catalog.all_models():
        owner, _, repo = spec.repo.lower().partition("/")
        if name in (spec.id, repo, f"{owner}-{repo}", f"{owner}_{repo}"):
            return spec
    return None


def stage(source: Path, target: Path) -> List[catalog.ModelSpec]:
    """Copy every model in ``source`` to ``target``, replacing what is there."""
    if target.is_dir():
        shutil.rmtree(target)
    folders = [p for p in sorted(source.iterdir()) if p.is_dir()] if source.is_dir() else []
    staged = []
    for folder in folders:
        spec = model_for(folder.name)
        if spec is None:
            raise BundleError(
                f"'{folder.name}' is not a model the app knows. Name the folder after a "
                "model id listed by: speech-pipeline models"
            )
        for file in sorted(folder.rglob("*")):
            relative = file.relative_to(folder)
            if not file.is_file() or relative.parts[0].startswith("."):
                continue
            if not matches(relative.as_posix(), (*spec.files, *CREDITS)):
                continue
            with open(file, "rb") as content:
                if content.read(40).startswith(b"version https://git-lfs"):
                    raise BundleError(
                        f"{file} is only a placeholder. Run 'git lfs pull' in {folder}."
                    )
            destination = target / spec.id / relative
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(file, destination)
        missing = [name for name in spec.required if not (target / spec.id / name).is_file()]
        if missing:
            raise BundleError(f"{spec.name} is incomplete, missing: {', '.join(missing)}")
        staged.append(spec)
    return staged


def main() -> int:
    parser = argparse.ArgumentParser(description="Prepare the models that ship inside the app.")
    parser.add_argument(
        "--require-speaker-model", action="store_true", help="fail when no speaker model is there"
    )
    options = parser.parse_args()
    try:
        staged = stage(SOURCE, TARGET)
    except BundleError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    for spec in staged:
        size = sum(f.stat().st_size for f in (TARGET / spec.id).rglob("*") if f.is_file())
        print(f"Bundling {spec.name} ({size / 1e6:.0f} MB)")
    if not any(spec.kind == catalog.DIARIZATION for spec in staged):
        if options.require_speaker_model:
            print(f"ERROR: no speaker model in {SOURCE}.", file=sys.stderr)
            return 1
        print(
            "NOTE: no speaker model is bundled. People will have to download one to see who "
            f"spoke. Put pyannote-community-1 in {SOURCE} to include it."
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
