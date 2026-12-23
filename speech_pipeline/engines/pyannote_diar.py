"""pyannote.audio speaker diarization (community-1)."""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional

from .. import intel
from ..audio import Audio
from .base import Diarization, Diarizer, RunContext, Turn
from .speaker_embeddings import SpeakerEmbeddings

logger = logging.getLogger(__name__)

# Share of the total time each step of the pipeline takes, roughly.
_STEPS = {"segmentation": (0.0, 0.35), "embeddings": (0.35, 0.95)}


def _turns(annotation: Any) -> List[Turn]:
    return [
        Turn(float(segment.start), float(segment.end), str(label))
        for segment, _track, label in annotation.itertracks(yield_label=True)
        if segment.end > segment.start
    ]


class PyannoteDiarizer(Diarizer):
    def __init__(self, *args: Any, **kwargs: Any):
        super().__init__(*args, **kwargs)
        self._pipeline: Any = None
        self._embeddings: Optional[SpeakerEmbeddings] = None

    @property
    def device_note(self) -> Optional[str]:
        if self._embeddings is not None and self._embeddings.on_intel:
            return None
        return super().device_note

    def load(self) -> None:
        import torch

        # pyannote warns that speeding up matrix products lowers accuracy and
        # switches it off itself; do it first to keep the log clean.
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False

        from pyannote.audio import Pipeline

        pipeline = Pipeline.from_pretrained(str(self.model_dir))
        if pipeline is None:
            raise RuntimeError(f"Could not load the pyannote pipeline in {self.model_dir}")
        if self.torch_device != "cpu":
            pipeline = pipeline.to(torch.device(self.torch_device))
        self._prepare_embeddings(pipeline)
        self._pipeline = pipeline

    def _prepare_embeddings(self, pipeline: Any) -> None:
        from pyannote.audio.models.embedding.wespeaker import BaseWeSpeakerResNet

        model = getattr(getattr(pipeline, "_embedding", None), "model_", None)
        if not isinstance(model, BaseWeSpeakerResNet):
            return
        self._embeddings = SpeakerEmbeddings(model)
        segmentation = pipeline._segmentation
        # Whole stretches per batch: one row for every speaker the model tells apart.
        pipeline.embedding_batch_size = 10 * len(segmentation.model.specifications.classes)
        if self.device == "intel":
            try:
                gpu = intel.find()
                if gpu is None:
                    raise RuntimeError("none found")
                samples = round(segmentation.duration * model.audio.sample_rate)
                self._embeddings.use_intel(gpu, samples)
            except Exception as exc:
                logger.warning("pyannote cannot use the Intel graphics: %s", exc)

    def close(self) -> None:
        self._pipeline = None
        if self._embeddings is not None:
            self._embeddings.close()
        self._embeddings = None

    def diarize(
        self,
        audio: Audio,
        *,
        min_speakers: Optional[int] = None,
        max_speakers: Optional[int] = None,
        ctx: Optional[RunContext] = None,
    ) -> Diarization:
        import torch

        if self._pipeline is None:
            raise RuntimeError("Diarization pipeline not loaded")
        ctx = ctx or RunContext()

        params: Dict[str, int] = {}
        if min_speakers is not None:
            params["min_speakers"] = min_speakers
        if max_speakers is not None:
            params["max_speakers"] = max_speakers

        def hook(
            step_name: str,
            step_artifact: Any,
            file: Any = None,
            total: Optional[int] = None,
            completed: Optional[int] = None,
        ) -> None:
            ctx.check()
            if step_name in _STEPS and total:
                low, high = _STEPS[step_name]
                ctx.report(low + (high - low) * (completed or 0) / total)

        # Given a path, pyannote 4 decodes with torchcodec, which only loads
        # with particular FFmpeg libraries installed. A waveform needs none.
        waveform = torch.from_numpy(audio.samples).unsqueeze(0)
        output = self._pipeline(
            {"waveform": waveform, "sample_rate": audio.sample_rate}, hook=hook, **params
        )
        # pyannote 4 returns DiarizeOutput, pyannote 3 a bare Annotation.
        annotation = getattr(output, "speaker_diarization", output)
        exclusive = getattr(output, "exclusive_speaker_diarization", None)
        ctx.report(1.0)
        return Diarization(
            _turns(annotation),
            exclusive=_turns(exclusive) if exclusive is not None else None,
        )
