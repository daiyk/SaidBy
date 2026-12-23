"""Keep everything on this machine: no usage tracking, no network by default.

Three libraries report usage unless told otherwise: pyannote.audio 4 (to
otel.pyannote.ai), onnxruntime 1.31+ (to Microsoft) and OpenVINO (to Google
Analytics, from the moment it is imported). They read their switch when they are
imported, as does huggingface_hub for its offline mode, so
:func:`apply` has to run before any of them is imported. ``speech_pipeline``
calls it as the first statement of its ``__init__``.

The only code here allowed online is the download worker
(``speech_pipeline.download``), which runs in its own process with
``SPEECH_PIPELINE_ONLINE=1`` and only when the user asks for a model. The
desktop app adds two more, also on request: ``speech_app.updates`` and
``speech_app.nvidia_install``.
"""

import os
import sys

ONLINE_FLAG = "SPEECH_PIPELINE_ONLINE"

_NO_TRACKING = {
    "PYANNOTE_METRICS_ENABLED": "false",
    "ORT_DISABLE_TELEMETRY": "1",
    "OPENVINO_TELEMETRY_OPTOUT": "1",
    "HF_HUB_DISABLE_TELEMETRY": "1",
    "DO_NOT_TRACK": "1",
    # Never attach a Hugging Face token found on the machine to a request;
    # the download worker passes the user's token explicitly.
    "HF_HUB_DISABLE_IMPLICIT_TOKEN": "1",
}

_OFFLINE = {
    "HF_HUB_OFFLINE": "1",
    "TRANSFORMERS_OFFLINE": "1",
}


def is_online_process() -> bool:
    """True only inside the download worker."""
    return os.environ.get(ONLINE_FLAG) == "1"


def apply() -> None:
    """Switch off tracking, and the network unless this is the download worker."""
    os.environ.update(_NO_TRACKING)
    # Only recent versions of OpenVINO's reporting package read that switch.
    # Without the package, which this line hides, OpenVINO reports nothing.
    sys.modules["openvino_telemetry"] = None  # type: ignore[assignment]
    if is_online_process():
        for name in _OFFLINE:
            os.environ.pop(name, None)
    else:
        os.environ.update(_OFFLINE)
    # Lets torch run the few operations Apple's GPU backend lacks on the CPU
    # instead of failing. Read when torch is imported.
    os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")


def silence_onnxruntime() -> None:
    """Switch ONNX Runtime's usage tracking off through its own call as well.

    The environment variable set above is reported not to be honoured by every
    build (Windows in particular), so engines that use ONNX Runtime call this
    before the library creates its first session.
    """
    try:
        import onnxruntime
    except ImportError:
        return
    disable = getattr(onnxruntime, "disable_telemetry_events", None)
    if disable is not None:
        disable()


def online_environment() -> dict:
    """Environment for the download worker process."""
    env = dict(os.environ)
    for name in _OFFLINE:
        env.pop(name, None)
    env.update(_NO_TRACKING)
    env[ONLINE_FLAG] = "1"
    return env
