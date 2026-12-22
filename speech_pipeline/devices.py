"""Pick the hardware the models run on."""

from __future__ import annotations

from functools import lru_cache
from typing import List, Optional

DEVICES = ("cpu", "cuda", "mps")

DEVICE_LABELS = {
    "cpu": "Processor (CPU)",
    "cuda": "NVIDIA graphics card",
    "mps": "Apple graphics (GPU)",
}


def _mps_available() -> bool:
    import torch

    backend = getattr(torch.backends, "mps", None)
    return bool(backend and backend.is_available())


@lru_cache(maxsize=1)
def available_devices() -> List[str]:
    """Devices usable on this machine, best first. Imports torch."""
    import torch

    found = []
    if torch.cuda.is_available():
        found.append("cuda")
    if _mps_available():
        found.append("mps")
    found.append("cpu")
    return found


def resolve_device(requested: Optional[str] = None) -> str:
    """Turn ``None``/``"auto"`` into the best device, and check explicit ones."""
    if requested is None or requested.lower() == "auto":
        return available_devices()[0]
    device = requested.lower()
    if device not in DEVICES:
        raise ValueError(f"Unsupported device '{device}'. Choose from 'cpu', 'cuda', or 'mps'.")
    if device not in available_devices():
        reason = {
            "cuda": "CUDA device requested but no NVIDIA graphics card is available.",
            "mps": "MPS device requested but Apple GPU acceleration is not available.",
        }[device]
        raise ValueError(reason)
    return device
