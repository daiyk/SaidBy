"""Pick the hardware the models run on."""

from __future__ import annotations

from functools import lru_cache
from typing import List, Optional

DEVICES = ("cpu", "cuda", "mps", "intel")

DEVICE_LABELS = {
    "cpu": "Processor (CPU)",
    "cuda": "NVIDIA graphics card",
    "mps": "Apple graphics (GPU)",
    "intel": "Intel graphics (GPU)",
}


def _is_available(device: str) -> bool:
    if device == "cpu":
        return True
    if device == "intel":
        from . import intel

        return intel.find() is not None
    import torch

    if device == "cuda":
        return torch.cuda.is_available()
    backend = getattr(torch.backends, "mps", None)
    return bool(backend and backend.is_available())


@lru_cache(maxsize=1)
def available_devices() -> List[str]:
    """Devices usable on this machine, best first. Imports torch."""
    from . import intel

    found = [device for device in ("cuda", "mps", "cpu") if _is_available(device)]
    gpu = intel.find()
    if gpu is not None:
        # The graphics of many desktop processors are slower than the processor.
        found.insert(len(found) - 1 if gpu.beats_processor else len(found), "intel")
    return found


def resolve_device(requested: Optional[str] = None) -> str:
    """Turn ``None``/``"auto"`` into the best device, and check explicit ones."""
    if requested is None or requested.lower() == "auto":
        # Nothing beats an NVIDIA card, so there is no need to look for other graphics.
        return "cuda" if _is_available("cuda") else available_devices()[0]
    device = requested.lower()
    if device not in DEVICES:
        raise ValueError(f"Unsupported device '{device}'. Choose from {', '.join(DEVICES)}.")
    if not _is_available(device):
        reason = {
            "cuda": "CUDA device requested but no NVIDIA graphics card is available.",
            "mps": "MPS device requested but Apple GPU acceleration is not available.",
            "intel": "Intel device requested but no usable Intel graphics were found.",
        }[device]
        raise ValueError(reason)
    return device
