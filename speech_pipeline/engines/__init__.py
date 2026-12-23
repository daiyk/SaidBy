"""Registry of the engines that run models.

An engine is a class implementing :class:`~speech_pipeline.engines.base.Transcriber`
or :class:`~speech_pipeline.engines.base.Diarizer`. Each catalogue entry names
its engine, and :func:`create` builds the right one. Engines are imported only
when first used, so a model's libraries (torch, CTranslate2, transformers,
pyannote) load only if that model is selected.

To support a new family of models, write the engine class and register it:

    from speech_pipeline import catalog, engines
    engines.register("my-engine", "my_package.my_module:MyTranscriber")
    catalog.register(catalog.ModelSpec(id="my-model", engine="my-engine", ...))
"""

from __future__ import annotations

from importlib import import_module
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Type, Union

from ..catalog import ModelSpec
from .base import (
    Cancelled,
    Diarization,
    Diarizer,
    Engine,
    RunContext,
    Segment,
    Transcriber,
    Transcript,
    Turn,
    Word,
)

__all__ = [
    "Cancelled",
    "Diarization",
    "Diarizer",
    "Engine",
    "RunContext",
    "Segment",
    "Transcriber",
    "Transcript",
    "Turn",
    "Word",
    "create",
    "engine_class",
    "register",
]

_registry: Dict[str, Union[str, Type[Engine]]] = {
    "faster-whisper": "speech_pipeline.engines.faster_whisper_asr:WhisperTranscriber",
    "cohere-transcribe": "speech_pipeline.engines.cohere_asr:CohereTranscriber",
    "pyannote": "speech_pipeline.engines.pyannote_diar:PyannoteDiarizer",
    "nemotron-diarization": "speech_pipeline.engines.nemotron_diar:NemotronDiarizer",
}


def register(name: str, target: Union[str, Type[Engine]]) -> None:
    """Register an engine class, or a ``"module:Class"`` path to import lazily."""
    _registry[name] = target


def engine_class(name: str) -> Type[Engine]:
    try:
        target = _registry[name]
    except KeyError:
        raise ValueError(
            f"Unknown engine '{name}'. Known engines: {', '.join(sorted(_registry))}"
        ) from None
    if isinstance(target, str):
        module_name, _, class_name = target.partition(":")
        target = getattr(import_module(module_name), class_name)
        _registry[name] = target
    return target


def create(
    spec: ModelSpec,
    model_dir: Path,
    device: str,
    options: Optional[Mapping[str, Any]] = None,
) -> Engine:
    """Build the engine for a catalogue model. Call ``load()`` before using it."""
    return engine_class(spec.engine)(spec, Path(model_dir), device, options)
