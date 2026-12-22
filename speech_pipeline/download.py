"""Download worker: the only part of the pipeline that uses the network.

Run as ``python -m speech_pipeline.download <model id> <target folder>`` (the
packaged app calls itself with ``--download-worker`` instead). It prints one
JSON object per line on standard output:

    {"event": "progress", "done": <bytes>, "total": <bytes>}
    {"event": "done"}
    {"event": "error", "message": "..."}

The Hugging Face token, when one is needed, arrives in ``HF_TOKEN``. The worker
stops when nobody reads its output any more, so it never outlives the app.
"""

from __future__ import annotations

import json
import os
import shutil
import sys
import threading
from pathlib import Path
from typing import List, Optional


def _emit(**event: object) -> None:
    if sys.stdout is None:  # started without anyone listening
        return
    try:
        sys.stdout.write(json.dumps(event) + "\n")
        sys.stdout.flush()
    except OSError:
        # The app was closed. Stop at once, from whichever thread this is: a
        # download must not go on unseen. The next one continues from here.
        os._exit(1)


def _size(folder: Path) -> int:
    total = 0
    for root, _dirs, files in os.walk(folder):
        for name in files:
            try:
                total += os.lstat(os.path.join(root, name)).st_size
            except OSError:
                pass
    return total


def run(model_id: str, target: Path) -> int:
    from speech_pipeline import catalog, privacy

    # Both switches are read when huggingface_hub is imported, so set them first.
    os.environ[privacy.ONLINE_FLAG] = "1"
    privacy.apply()
    # Plain HTTPS keeps every byte inside the target folder (resumable partial
    # files included); the Xet transfer client keeps a second cache elsewhere.
    os.environ["HF_HUB_DISABLE_XET"] = "1"
    os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"

    from huggingface_hub import snapshot_download

    spec = catalog.get(model_id)
    token = os.environ.get("HF_TOKEN") or None
    patterns = list(spec.files) or None
    target.mkdir(parents=True, exist_ok=True)

    plan = snapshot_download(
        spec.repo, local_dir=str(target), allow_patterns=patterns, token=token, dry_run=True
    )
    total = sum(item.file_size or 0 for item in plan)

    stop = threading.Event()

    def report() -> None:
        # The target holds nothing but this model, partial files included, so
        # its size is the progress. This also counts a resumed download right.
        while True:
            _emit(event="progress", done=min(_size(target), total), total=total)
            if stop.wait(0.5):
                return

    reporter = threading.Thread(target=report, daemon=True)
    reporter.start()
    try:
        snapshot_download(spec.repo, local_dir=str(target), allow_patterns=patterns, token=token)
    finally:
        stop.set()
        reporter.join(timeout=2)
    # Bookkeeping of the download itself, not part of the model.
    shutil.rmtree(target / ".cache", ignore_errors=True)
    _emit(event="progress", done=total, total=total)
    _emit(event="done")
    return 0


def main(argv: Optional[List[str]] = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    if len(args) != 2:
        _emit(event="error", message="usage: download <model id> <target folder>")
        return 2
    try:
        return run(args[0], Path(args[1]))
    except KeyboardInterrupt:
        return 130
    except Exception as exc:  # reported to the parent, which shows it to the user
        _emit(event="error", message=f"{type(exc).__name__}: {exc}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
