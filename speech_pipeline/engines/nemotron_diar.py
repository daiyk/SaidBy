"""NVIDIA Nemotron 3 Diarization through transformers.

The model has eight fixed speaker outputs: it cannot be told how many people
speak, and it cannot tell more than eight apart.
"""

from __future__ import annotations

import logging
import math
from typing import Any, Optional

from ..audio import Audio
from .base import Diarization, Diarizer, RunContext, Turn

logger = logging.getLogger(__name__)


class NemotronDiarizer(Diarizer):
    def __init__(self, *args: Any, **kwargs: Any):
        super().__init__(*args, **kwargs)
        self._model: Any = None
        self._processor: Any = None

    def load(self) -> None:
        from transformers import AutoModelForAudioFrameClassification, AutoProcessor

        folder = str(self.model_dir)
        self._processor = AutoProcessor.from_pretrained(folder, local_files_only=True)
        model = AutoModelForAudioFrameClassification.from_pretrained(folder, local_files_only=True)
        self._model = model.to(self.torch_device).eval()

    def close(self) -> None:
        self._model = None
        self._processor = None

    def diarize(
        self,
        audio: Audio,
        *,
        min_speakers: Optional[int] = None,
        max_speakers: Optional[int] = None,
        ctx: Optional[RunContext] = None,
    ) -> Diarization:
        import torch

        if self._model is None or self._processor is None:
            raise RuntimeError("Nemotron diarization model not loaded")
        ctx = ctx or RunContext()
        if min_speakers is not None or max_speakers is not None:
            logger.info(
                "%s ignores the requested number of speakers: it always looks for up to %s.",
                self.spec.name,
                self.spec.max_speakers,
            )

        inputs = self._processor(audio.samples, sampling_rate=audio.sample_rate)
        inputs = inputs.to(self._model.device, dtype=self._model.dtype)

        # The model walks through a recording chunk by chunk, calling its inner
        # network once per chunk: count those calls for progress and cancelling.
        config = self._model.config
        frames = inputs["input_features"].shape[1]
        encoder_frames = math.ceil(frames / config.audio_config.subsampling_factor)
        chunks = max(1, math.ceil(encoder_frames / config.chunk_length))
        seen = 0

        def after_chunk(_module: Any, _args: Any, _output: Any) -> None:
            nonlocal seen
            seen += 1
            ctx.check()
            ctx.report(seen / chunks)

        handle = self._model.model.register_forward_hook(after_chunk)
        try:
            with torch.inference_mode():
                logits = self._model(**inputs).logits
        finally:
            handle.remove()

        found = self._processor.extract_speaker_dict(logits, inputs["attention_mask"])[0]
        turns = [
            Turn(float(item["Start"]), float(item["End"]), f"SPEAKER_{int(item['Speaker']):02d}")
            for item in found
            if item["End"] > item["Start"]
        ]
        ctx.report(1.0)
        return Diarization(turns)
