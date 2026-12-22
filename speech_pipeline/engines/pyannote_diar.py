"""pyannote.audio speaker diarization (community-1)."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from ..audio import Audio
from .base import Diarization, Diarizer, RunContext, Turn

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
        if self.device != "cpu":
            pipeline = pipeline.to(torch.device(self.device))
        self._pipeline = pipeline

    def close(self) -> None:
        self._pipeline = None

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
