"""The models users can pick, and which engine runs each of them.

Adding a model that an existing engine can run is one :class:`ModelSpec` entry
here. Adding a new kind of model is one engine class (see
``speech_pipeline.engines``) plus the entries that use it. Nothing else in the
pipeline, the command line or the app names a specific model.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Mapping, Optional, Tuple

ASR = "asr"
DIARIZATION = "diarization"

# Files of a CTranslate2 Whisper repository that faster-whisper reads.
_WHISPER_FILES = (
    "config.json",
    "preprocessor_config.json",
    "model.bin",
    "tokenizer.json",
    "vocabulary.*",
)
_WHISPER_REQUIRED = ("config.json", "model.bin", "tokenizer.json")

_COHERE_FILES = (
    "config.json",
    "generation_config.json",
    "model.safetensors",
    "processor_config.json",
    "chat_template.jinja",
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "alignment_tokenizer/*",
)
_COHERE_REQUIRED = (
    "config.json",
    "model.safetensors",
    "processor_config.json",
    "tokenizer.json",
    "alignment_tokenizer/tokenizer.json",
)
COHERE_LANGUAGES = (
    "ar",
    "de",
    "el",
    "en",
    "es",
    "fr",
    "it",
    "ja",
    "ko",
    "nl",
    "pl",
    "pt",
    "vi",
    "zh",
)


@dataclass(frozen=True)
class ModelSpec:
    """One downloadable model."""

    id: str
    kind: str  # ASR or DIARIZATION
    engine: str  # name of the engine class that runs it
    name: str
    repo: str  # Hugging Face repository
    size_bytes: int  # download size, for display before the exact size is known
    summary: str
    license: str
    license_url: str
    # Patterns of the repository files to download; empty means all of them.
    files: Tuple[str, ...] = ()
    # Files that must exist for the model to count as installed.
    required: Tuple[str, ...] = ()
    # Language codes the model handles; None means "see the engine" (Whisper: ~100).
    languages: Optional[Tuple[str, ...]] = None
    # The repository asks users to accept terms, so downloads need a token.
    gated: bool = False
    # Diarization: whether min/max speaker hints are honoured, and any hard limit.
    speaker_hints: bool = False
    max_speakers: Optional[int] = None
    # Rough guides shown in the app, 1 (lowest) to 5.
    accuracy: int = 3
    speed: int = 3
    recommended: bool = False
    # Shown under "more models" rather than in the main list.
    legacy: bool = False
    credit: str = ""
    options: Mapping[str, Any] = field(default_factory=dict)

    def public(self) -> Dict[str, Any]:
        """Plain data for the app's interface."""
        return {
            "id": self.id,
            "kind": self.kind,
            "engine": self.engine,
            "name": self.name,
            "repo": self.repo,
            "size_bytes": self.size_bytes,
            "summary": self.summary,
            "license": self.license,
            "license_url": self.license_url,
            "languages": list(self.languages) if self.languages is not None else None,
            "gated": self.gated,
            "speaker_hints": self.speaker_hints,
            "max_speakers": self.max_speakers,
            "accuracy": self.accuracy,
            "speed": self.speed,
            "recommended": self.recommended,
            "legacy": self.legacy,
            "credit": self.credit,
        }


def _whisper(
    size: str,
    megabytes: float,
    summary: str,
    *,
    repo: Optional[str] = None,
    name: Optional[str] = None,
    accuracy: int,
    speed: int,
    recommended: bool = False,
    legacy: bool = False,
) -> ModelSpec:
    return ModelSpec(
        id=f"whisper-{size}",
        kind=ASR,
        engine="faster-whisper",
        name=name or f"Whisper {size}",
        repo=repo or f"Systran/faster-whisper-{size}",
        size_bytes=int(megabytes * 1e6),
        summary=summary,
        license="MIT",
        license_url="https://github.com/openai/whisper/blob/main/LICENSE",
        files=_WHISPER_FILES,
        required=_WHISPER_REQUIRED,
        accuracy=accuracy,
        speed=speed,
        recommended=recommended,
        legacy=legacy,
        credit="Whisper by OpenAI, converted for CTranslate2 (faster-whisper).",
    )


def _cohere(suffix: str, name: str, megabytes: float, summary: str, **scores: Any) -> ModelSpec:
    return ModelSpec(
        id=f"cohere-transcribe-2{suffix}",
        kind=ASR,
        engine="cohere-transcribe",
        name=name,
        repo=f"CohereLabs/cohere-transcribe-2.0{suffix}",
        size_bytes=int(megabytes * 1e6),
        summary=summary,
        license="Apache 2.0",
        license_url="https://www.apache.org/licenses/LICENSE-2.0",
        files=_COHERE_FILES,
        required=_COHERE_REQUIRED,
        languages=COHERE_LANGUAGES,
        credit="Cohere Transcribe 2 by Cohere Labs.",
        **scores,
    )


_BUILTIN: Tuple[ModelSpec, ...] = (
    _whisper(
        "tiny",
        78,
        "Fastest and smallest. Good for a quick look, not for final text.",
        accuracy=1,
        speed=5,
    ),
    _whisper("base", 148, "Small and quick, with basic accuracy.", accuracy=2, speed=5),
    _whisper("small", 486, "A fair balance on slower computers.", accuracy=3, speed=4),
    _whisper("medium", 1531, "Accurate, at a moderate speed.", accuracy=4, speed=3),
    _whisper(
        "large-v3-turbo",
        1622,
        "Close to large-v3 accuracy at several times the speed.",
        repo="dropbox-dash/faster-whisper-large-v3-turbo",
        name="Whisper large-v3 turbo",
        accuracy=4,
        speed=4,
        recommended=True,
    ),
    _whisper(
        "large-v3", 3091, "The most accurate Whisper. About 100 languages.", accuracy=5, speed=2
    ),
    _whisper(
        "large-v2", 3090, "The previous large Whisper model.", accuracy=4, speed=2, legacy=True
    ),
    _cohere(
        "",
        "Cohere Transcribe 2",
        4300,
        "Best published accuracy in its 14 languages, with word timing built in.",
        accuracy=5,
        speed=3,
    ),
    _cohere(
        "-nano",
        "Cohere Transcribe 2 Nano",
        916,
        "A small, fast version of Cohere Transcribe 2. Same 14 languages.",
        accuracy=4,
        speed=4,
    ),
    ModelSpec(
        id="pyannote-community-1",
        kind=DIARIZATION,
        engine="pyannote",
        name="pyannote community-1",
        repo="pyannote/speaker-diarization-community-1",
        size_bytes=int(33.7e6),
        summary="Works with any number of speakers and accepts a speaker count.",
        license="CC BY 4.0",
        license_url="https://creativecommons.org/licenses/by/4.0/",
        files=("config.yaml", "embedding/*", "segmentation/*", "plda/*"),
        required=(
            "config.yaml",
            "embedding/pytorch_model.bin",
            "segmentation/pytorch_model.bin",
            "plda/plda.npz",
            "plda/xvec_transform.npz",
        ),
        gated=True,
        speaker_hints=True,
        accuracy=4,
        speed=3,
        recommended=True,
        credit=(
            "speaker-diarization-community-1 by pyannote, licensed under CC BY 4.0, " "unmodified."
        ),
    ),
    ModelSpec(
        id="nemotron-3-diarization",
        kind=DIARIZATION,
        engine="nemotron-diarization",
        name="NVIDIA Nemotron 3 Diarization",
        repo="nvidia/Nemotron-3-Diarization",
        size_bytes=int(397e6),
        summary="Strong on conversations of up to 8 speakers. Cannot be given a speaker count.",
        license="OpenMDW 1.1",
        license_url="https://openmdw.ai/license/1-1/",
        files=("config.json", "processor_config.json", "model.safetensors"),
        required=("config.json", "processor_config.json", "model.safetensors"),
        max_speakers=8,
        accuracy=4,
        speed=4,
        credit="Nemotron 3 Diarization by NVIDIA, under the OpenMDW License 1.1.",
    ),
)

DEFAULT_ASR = "whisper-large-v3"
DEFAULT_DIARIZATION = "pyannote-community-1"

# Names accepted by earlier versions of the command line and of ``.env`` files.
_ALIASES = {
    "tiny": "whisper-tiny",
    "base": "whisper-base",
    "small": "whisper-small",
    "medium": "whisper-medium",
    "large": "whisper-large-v3",
    "large-v2": "whisper-large-v2",
    "large-v3": "whisper-large-v3",
    "large-v3-turbo": "whisper-large-v3-turbo",
    "turbo": "whisper-large-v3-turbo",
    "pyannote/speaker-diarization-community-1": "pyannote-community-1",
    "nvidia/nemotron-3-diarization": "nemotron-3-diarization",
    "cohere": "cohere-transcribe-2",
    "cohere-nano": "cohere-transcribe-2-nano",
}

_models: Dict[str, ModelSpec] = {spec.id: spec for spec in _BUILTIN}


def register(spec: ModelSpec) -> None:
    """Add a model, or replace the one with the same id."""
    if spec.kind not in (ASR, DIARIZATION):
        raise ValueError(f"Unknown model kind: {spec.kind}")
    _models[spec.id] = spec


def all_models(kind: Optional[str] = None) -> List[ModelSpec]:
    return [spec for spec in _models.values() if kind is None or spec.kind == kind]


def resolve_id(name: str) -> str:
    """Catalogue id for a model id, an old-style name or a repository name."""
    key = name.strip()
    if key in _models:
        return key
    lowered = key.lower()
    if lowered in _models:
        return lowered
    if lowered in _ALIASES:
        return _ALIASES[lowered]
    for spec in _models.values():
        if spec.repo.lower() == lowered:
            return spec.id
    raise KeyError(name)


def get(name: str, kind: Optional[str] = None) -> ModelSpec:
    """Look a model up, raising ``ValueError`` with the valid names if unknown."""
    try:
        spec = _models[resolve_id(name)]
    except KeyError:
        spec = None
    if spec is None or (kind is not None and spec.kind != kind):
        label = {ASR: "speech", DIARIZATION: "speaker"}.get(kind or "", "")
        valid = ", ".join(s.id for s in all_models(kind))
        raise ValueError(
            f"Unknown {label + ' ' if label else ''}model: {name}. Valid models: {valid}"
        )
    return spec
