"""Settings the user can change, kept in a JSON file in the app's data folder."""

from __future__ import annotations

import json
import logging
import os
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Any, Dict, Optional

from speech_pipeline import catalog
from speech_pipeline.config import MODE_DIARIZE, PIPELINE_MODES
from speech_pipeline.devices import DEVICES
from speech_pipeline.export import TRANSCRIPT_FORMATS

logger = logging.getLogger(__name__)


@dataclass
class Settings:
    # Last choices on the main screen, restored at the next start
    mode: str = MODE_DIARIZE
    asr_model: str = ""
    diarization_model: str = ""
    language: str = "auto"
    speaker_label: str = "Speaker"

    # What jobs run on, unless another choice is made for a job
    device: str = "auto"

    # Save a transcript file as soon as a job finishes
    auto_save: bool = False
    auto_save_format: str = "srt"
    # "" saves next to the source file, otherwise into this folder
    auto_save_folder: str = ""

    # Keep a small audio copy with each result so it can be played back later
    keep_preview_audio: bool = True

    # Run Whisper on the Apple GPU. Several times faster on Apple Silicon, but
    # its engine still calls the feature experimental, so it is opt-in.
    whisper_apple_gpu: bool = False

    # The user answered the offer of the NVIDIA add-on; do not ask again
    nvidia_offer_dismissed: bool = False

    # Only used to download models whose terms must be accepted on Hugging Face
    huggingface_token: str = ""

    def public(self) -> Dict[str, Any]:
        """Settings for the interface: the token itself never leaves the backend."""
        data = asdict(self)
        data["has_token"] = bool(data.pop("huggingface_token"))
        return data

    def update(self, changes: Dict[str, Any]) -> None:
        known = {f.name: f.type for f in fields(self)}
        for name, value in changes.items():
            if name not in known:
                continue
            current = getattr(self, name)
            if isinstance(current, bool):
                value = bool(value)
            elif isinstance(current, str):
                value = "" if value is None else str(value).strip()
            setattr(self, name, value)
        self._normalise()

    def _normalise(self) -> None:
        if self.mode not in PIPELINE_MODES:
            self.mode = MODE_DIARIZE
        if self.auto_save_format not in TRANSCRIPT_FORMATS:
            self.auto_save_format = "srt"
        if self.device not in ("auto", *DEVICES):
            self.device = "auto"
        for name, kind in (("asr_model", catalog.ASR), ("diarization_model", catalog.DIARIZATION)):
            value = getattr(self, name)
            if value:
                try:
                    setattr(self, name, catalog.get(value, kind).id)
                except ValueError:
                    setattr(self, name, "")
        self.speaker_label = self.speaker_label or "Speaker"
        self.language = (self.language or "auto").lower()


def load(path: Path) -> Settings:
    settings = Settings()
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(raw, dict):
            settings.update(raw)
    except FileNotFoundError:
        pass
    except (OSError, ValueError) as exc:
        logger.warning("Could not read settings (%s); using defaults.", exc)
    return settings


def save(settings: Settings, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(asdict(settings), indent=2), encoding="utf-8")
    try:
        os.chmod(temporary, 0o600)  # the file can hold an access token
    except OSError:
        pass
    os.replace(temporary, path)


def token_or_none(settings: Settings) -> Optional[str]:
    return settings.huggingface_token or None
