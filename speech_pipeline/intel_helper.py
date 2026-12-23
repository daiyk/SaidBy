"""The process that works with the Intel graphics. Started by ``speech_pipeline.intel``.

It reads a question from its standard input, writes the answer to its standard
output, and ends when the input ends. A question is a time limit in seconds, the
name of a method of :class:`Worker` and its arguments. No other part of the project
runs OpenVINO.
"""

from __future__ import annotations

import faulthandler
import os
import pickle
import sys
from importlib import import_module
from typing import Any, Optional, Tuple

import numpy as np


class Worker:
    def __init__(self) -> None:
        import openvino

        self._f16 = openvino.Type.f16
        self._core = openvino.Core()
        self._request: Any = None

    def find(self) -> Optional[Tuple[str, str, float]]:
        """OpenVINO's name of the fastest Intel graphics, their full name and speed."""
        found = []
        for number in self._core.get_property("GPU", "AVAILABLE_DEVICES"):
            device = f"GPU.{number}"
            # OpenVINO also lists graphics of other makers.
            if "vendor=0x8086" in self._core.get_property(device, "DEVICE_ARCHITECTURE"):
                speed = self._core.get_property(device, "DEVICE_GOPS").get(self._f16, 0.0)
                name = self._core.get_property(device, "FULL_DEVICE_NAME")
                found.append((device, str(name), float(speed)))
        return max(found, key=lambda gpu: gpu[2], default=None)

    def load(self, device: str, builder: str, *args: Any) -> None:
        """Get a network from ``builder`` ("module:function") and prepare it."""
        module, function = builder.split(":")
        model = getattr(import_module(module), function)(*args)
        # The CPU stands in for graphics in comparisons with FP32 reference models.
        # OpenVINO otherwise selects BF16 or FP16 on CPUs that support it.
        config = {"INFERENCE_PRECISION_HINT": "f32"} if device == "CPU" else {}
        self._request = self._core.compile_model(model, device, config).create_infer_request()

    def run(self, batch: np.ndarray) -> np.ndarray:
        results = [self._request.infer([one[None]])[0] for one in batch]
        result: np.ndarray = np.concatenate(results)
        if not np.isfinite(result).all():
            raise ValueError("the results are not numbers")
        return result


def main() -> int:
    questions = os.fdopen(os.dup(0), "rb")
    answers = os.fdopen(os.dup(1), "wb")
    # What a library or driver prints must not end up between the answers.
    os.dup2(2, 1)
    worker = None
    while True:
        try:
            limit, name, args = pickle.load(questions)
        except (EOFError, pickle.UnpicklingError):  # the app was closed
            return 0
        # Ends this process if the driver hangs, even when the app is gone by then.
        faulthandler.dump_traceback_later(limit, exit=True, file=2)
        try:
            worker = worker or Worker()
            answer = (True, getattr(worker, name)(*args))
        except BaseException as exc:  # openvino calls sys.exit() when files are missing
            answer = (False, str(exc).strip() or type(exc).__name__)
        faulthandler.cancel_dump_traceback_later()
        try:
            pickle.dump(answer, answers, protocol=pickle.HIGHEST_PROTOCOL)
            answers.flush()
        except OSError:  # the app was closed in the meantime
            return 0


if __name__ == "__main__":
    sys.exit(main())
