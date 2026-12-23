"""Faster voice prints for pyannote, on every device and on Intel graphics.

pyannote cuts a recording into overlapping stretches of ten seconds and asks for
one voice print per speaker of each stretch, three times in a row for the same
sound. Nearly all the work happens before the network looks at which speaker is
meant, so doing that part once per stretch gives the same result in a third of
the time. The same part is what Intel graphics can take over.
"""

from __future__ import annotations

import logging
from typing import Any, List, Optional

import numpy as np

from ..intel import IntelGpu, Network

logger = logging.getLogger(__name__)

# How closely the graphics have to agree with the processor (cosine similarity).
# Rounding to half precision costs about 0.0006 with the noise compared here.
_AGREEMENT = 0.99


def _layers(resnet: Any) -> List[Any]:
    """The numbers of the network before the pooling, as :func:`build` needs them:
    the first layer, then two layers and the shortcut, if any, of every block."""

    def convolution(layer: Any, norm: Any) -> Any:
        # A trained batch normalisation only scales and shifts, so its scale
        # goes into the weights and its shift becomes the bias.
        scale = norm.weight / (norm.running_var + norm.eps).sqrt()
        shift = norm.bias - norm.running_mean * scale
        weight = layer.weight * scale[:, None, None, None]
        bias = shift[None, :, None, None]
        options = [list(layer.stride), list(layer.padding), list(layer.padding)]
        return weight.cpu().numpy(), bias.cpu().numpy(), [*options, list(layer.dilation)]

    layers = [convolution(resnet.conv1, resnet.bn1)]
    for group in (resnet.layer1, resnet.layer2, resnet.layer3, resnet.layer4):
        for block in group:
            shortcut = convolution(*block.shortcut) if block.shortcut else None
            layers.append(
                (convolution(block.conv1, block.bn1), convolution(block.conv2, block.bn2), shortcut)
            )
    return layers


def build(layers: List[Any], frames: int, features: int) -> Any:
    """The network before the pooling as an OpenVINO model.

    Does what ``ResNet.forward_frames`` of pyannote's WeSpeaker model does:
    (1, frames, features) to (1, channels, features / 8, frames / 8).
    """
    import openvino
    from openvino import opset13 as ops

    def convolution(x: Any, layer: Any) -> Any:
        weight, bias, options = layer
        return ops.add(ops.convolution(x, ops.constant(weight), *options), ops.constant(bias))

    fbank = ops.parameter([1, frames, features], np.float32)
    x = ops.transpose(fbank, ops.constant(np.array([0, 2, 1])))
    x = ops.unsqueeze(x, ops.constant(np.array([1])))
    x = ops.relu(convolution(x, layers[0]))
    for first, second, shortcut in layers[1:]:
        y = convolution(ops.relu(convolution(x, first)), second)
        x = ops.relu(ops.add(y, convolution(x, shortcut) if shortcut else x))
    return openvino.Model([x], [fbank], "speaker_embedding")


class SpeakerEmbeddings:
    """Takes the place of ``forward`` in pyannote's WeSpeaker model."""

    def __init__(self, model: Any):
        self._model = model
        self._original = model.forward
        self._network: Optional[Network] = None
        model.forward = self

    @property
    def on_intel(self) -> bool:
        return self._network is not None

    def use_intel(self, gpu: IntelGpu, samples: int) -> None:
        """Move the work to the graphics, for stretches of ``samples`` samples."""
        import torch

        resnet = self._model.resnet
        with torch.inference_mode():
            fbank = self._model.compute_fbank(torch.randn(1, 1, samples))
            expected = resnet.forward_frames(fbank).flatten()
            builder = "speech_pipeline.engines.speaker_embeddings:build"
            network = Network(gpu, builder, _layers(resnet), *fbank.shape[1:])
            try:
                result = torch.from_numpy(network(fbank.numpy())).flatten()
                agreement = float(torch.cosine_similarity(result, expected, dim=0))
                if not agreement > _AGREEMENT:
                    raise RuntimeError(f"wrong results, agreement {agreement:.3f}")
            except Exception:
                network.close()
                raise
        self._network = network

    def close(self) -> None:
        if self._network is not None:
            self._network.close()
        self._network = None

    def __call__(self, waveforms: Any, weights: Any = None) -> Any:
        import torch

        if weights is None or weights.dim() != 2:
            return self._original(waveforms, weights)
        new = torch.ones(len(waveforms), dtype=torch.bool)
        new[1:] = (waveforms[1:] != waveforms[:-1]).flatten(1).any(1).cpu()
        frames = self._frames(self._model.compute_fbank(waveforms[new]))
        frames = frames[new.cumsum(0) - 1]
        return self._model.resnet.forward_embedding(frames, weights=weights)[1]

    def _frames(self, fbank: Any) -> Any:
        import torch

        if self._network is not None:
            try:
                return torch.from_numpy(self._network(fbank.numpy()))
            except Exception as exc:
                logger.warning("The Intel graphics failed (%s); using the processor.", exc)
                self.close()
        return self._model.resnet.forward_frames(fbank)
