"""Whisper's encoder on Intel graphics.

The encoder turns 30 seconds of sound into numbers that the decoder reads while
it writes the text. It always does the same amount of work, which suits graphics
well, and in large-v3-turbo it takes most of the time. The decoder works word by
word and is no faster there, so it stays in CTranslate2 on the processor, with
everything faster-whisper does around it.

The weights come from the CTranslate2 model that is installed anyway, so nothing
else has to be downloaded.
"""

from __future__ import annotations

import mmap
import struct
from pathlib import Path
from typing import Any, Dict

import numpy as np

FRAMES = 3000  # 30 seconds, the length Whisper always works on

_FILE_VERSION = 6  # of CTranslate2's model.bin
_FLOATS = {0: np.float32, 4: np.float16}
_PREFIX = "encoder/"
# The width of Whisper Small. The encoders of Tiny and Base are so quick that the
# processor finishes a recording just as fast.
_SMALLEST_WIDTH = 768


def read_weights(model_file: Path) -> Dict[str, np.ndarray]:
    """The encoder's part of a CTranslate2 ``model.bin``, by variable name.

    The file is a list of variables, written by ``ModelSpec._serialize`` in
    ``ctranslate2.specs.model_spec``. The arrays point into the file, which is not
    read until they are used.
    """
    with open(model_file, "rb") as file:
        data = mmap.mmap(file.fileno(), 0, access=mmap.ACCESS_COPY)
    position = 0

    def number(kind: str) -> int:
        nonlocal position
        (value,) = struct.unpack_from("<" + kind, data, position)
        position += struct.calcsize("<" + kind)
        return int(value)

    def text() -> str:
        nonlocal position
        length = number("H")  # counts the zero at the end
        value = data[position : position + length - 1].decode("utf-8")
        position += length
        return value

    version, name = number("I"), text()
    if version != _FILE_VERSION or name != "WhisperSpec":
        raise ValueError(f"unknown model format: {name} in version {version}")
    number("I")  # revision
    weights: Dict[str, np.ndarray] = {}
    for _ in range(number("I")):
        name = text()
        shape = [number("I") for _ in range(number("B"))]
        kind, size = number("B"), number("I")
        if name.startswith(_PREFIX):
            if name == "encoder/num_heads":
                weights["num_heads"] = np.frombuffer(data, np.int16, 1, position)
            elif kind in _FLOATS:
                values = np.frombuffer(data, _FLOATS[kind], int(np.prod(shape)), position)
                weights[name.removeprefix(_PREFIX)] = values.reshape(shape)
            elif shape:
                raise ValueError(f"{name} is not stored as floating point numbers")
        position += size
    return weights


def is_worthwhile(weights: Dict[str, np.ndarray]) -> bool:
    """Whether the model is large enough to gain from graphics."""
    return bool(weights["conv1/weight"].shape[0] >= _SMALLEST_WIDTH)


def build(model_file: str) -> Any:
    """The encoder as an OpenVINO model: (1, mels, 3000) to (1, 1500, width)."""
    import openvino
    from openvino import opset13 as ops

    weights = read_weights(Path(model_file))
    heads = int(weights["num_heads"][0])
    width, mels, _ = weights["conv1/weight"].shape

    def constant(name: str) -> Any:
        return ops.convert(ops.constant(weights[name], shared_memory=True), "f32")

    def numbers(*values: int) -> Any:
        return ops.constant(np.array(values, np.int64))

    def convolution(x: Any, name: str, stride: int) -> Any:
        bias = ops.reshape(constant(f"{name}/bias"), numbers(1, -1, 1), False)
        x = ops.convolution(x, constant(f"{name}/weight"), [stride], [1], [1], [1])
        return ops.gelu(ops.add(x, bias), "erf")

    def normalise(x: Any, name: str) -> Any:
        x = ops.mvn(x, numbers(-1), True, 1e-5, "INSIDE_SQRT")
        return ops.add(ops.multiply(x, constant(f"{name}/gamma")), constant(f"{name}/beta"))

    def linear(x: Any, name: str) -> Any:
        x = ops.matmul(x, constant(f"{name}/weight"), False, True)
        return ops.add(x, constant(f"{name}/bias"))

    def attention(x: Any, name: str) -> Any:
        x = linear(normalise(x, f"{name}/layer_norm"), f"{name}/linear_0")
        # One matrix makes queries, keys and values: split them, then the heads.
        x = ops.reshape(x, numbers(1, -1, 3, heads, width // heads), False)
        x = ops.transpose(x, numbers(2, 0, 3, 1, 4))
        query, key, value = (
            ops.gather(x, ops.constant(np.int64(i)), ops.constant(np.int64(0))) for i in range(3)
        )
        x = ops.scaled_dot_product_attention(query, key, value, causal=False)
        x = ops.reshape(ops.transpose(x, numbers(0, 2, 1, 3)), numbers(1, -1, width), False)
        return linear(x, f"{name}/linear_1")

    def feed_forward(x: Any, name: str) -> Any:
        x = linear(normalise(x, f"{name}/layer_norm"), f"{name}/linear_0")
        return linear(ops.gelu(x, "erf"), f"{name}/linear_1")

    spectrogram = ops.parameter([1, mels, FRAMES], np.float32)
    x = convolution(convolution(spectrogram, "conv1", 1), "conv2", 2)
    x = ops.add(ops.transpose(x, numbers(0, 2, 1)), constant("position_encodings/encodings"))
    layer = 0
    while f"layer_{layer}/self_attention/linear_0/weight" in weights:
        x = ops.add(x, attention(x, f"layer_{layer}/self_attention"))
        x = ops.add(x, feed_forward(x, f"layer_{layer}/ffn"))
        layer += 1
    return openvino.Model([normalise(x, "layer_norm")], [spectrogram], "whisper_encoder")
