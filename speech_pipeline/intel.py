"""Intel graphics, used through OpenVINO.

PyTorch and CTranslate2 cannot use the graphics built into most Intel
processors. OpenVINO can, so an engine hands it the one network that gains most
there and keeps everything else on the processor. Which networks are worth it was
measured: see ``specs/intel-gpu.md``.

A graphics driver can end its process without any error that Python could catch,
and it can hang. So everything that touches the graphics runs in a helper process
(``speech_pipeline.intel_helper``). When that is lost, the engine gets an ordinary
error and goes on with the processor.
"""

from __future__ import annotations

import importlib.util
import logging
import os
import pickle
import subprocess
import sys
import tempfile
import threading
import weakref
from dataclasses import dataclass
from functools import lru_cache
from typing import Any, List, Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)

# An answer that takes longer will not come: the driver hangs. On an Iris Xe, looking
# took 1 second and preparing the largest network 5.
_LIMIT_SECONDS = {"find": 30, "load": 100, "run": 100}
# The helper ends itself then. If it cannot, because the driver hangs while Windows
# loads it, the app does so this much later. It also covers the start of the helper.
_EXTRA_SECONDS = 30
# Graphics are the automatic choice from this many billion half-precision
# operations per second for each processor thread. It is a careful guess between
# two computers: an Iris Xe beside an i9-13900H has 230 and is much faster than the
# processor; a UHD 770 beside an i5-13500 has 79 and was reported to be slower, with
# all of Whisper in OpenVINO.
_WORTH_IT = 150


@dataclass(frozen=True)
class IntelGpu:
    device: str  # OpenVINO's name for it, such as "GPU.0"
    name: str
    gops: float  # billion half-precision operations per second

    @property
    def beats_processor(self) -> bool:
        return self.gops / (os.cpu_count() or 1) >= _WORTH_IT


class HelperLost(RuntimeError):
    """The helper process ended or was ended before it answered."""


def _command() -> List[str]:
    if getattr(sys, "frozen", False):
        # The packaged app has no separate Python; it starts itself as the helper.
        return [sys.executable, "--intel-helper"]
    # -P: do not import Python files that happen to lie in the current folder.
    return [sys.executable, "-P", "-m", "speech_pipeline.intel_helper"]


class Helper:
    """A running helper process. ``close()`` ends it."""

    def __init__(self) -> None:
        self._messages = tempfile.TemporaryFile()
        self._process = subprocess.Popen(
            _command(),
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=self._messages,
            # Some drivers leave a file with messages in the current folder.
            cwd=tempfile.gettempdir(),
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        self.close = weakref.finalize(self, _end, self._process)

    def ask(self, question: str, *args: Any) -> Any:
        """The answer of a method of ``intel_helper.Worker``."""
        process = self._process
        assert process.stdin is not None and process.stdout is not None
        limit = _LIMIT_SECONDS[question]
        message = (limit, question, args)
        watch = threading.Timer(limit + _EXTRA_SECONDS, process.kill)
        watch.daemon = True
        watch.start()
        try:
            pickle.dump(message, process.stdin, protocol=pickle.HIGHEST_PROTOCOL)
            process.stdin.flush()
            worked, answer = pickle.load(process.stdout)
        except (OSError, ValueError, EOFError, pickle.UnpicklingError) as exc:
            raise HelperLost(self._last_words()) from exc
        except BaseException:  # Ctrl+C: the next question must not get this answer
            self.close()
            raise
        finally:
            watch.cancel()
        if not worked:
            raise RuntimeError(answer)
        return answer

    def _last_words(self) -> str:
        self.close()
        self._messages.seek(0)
        text = self._messages.read()[-1000:].decode("utf-8", errors="replace").strip()
        code = self._process.wait()  # another thread may just be ending it
        return f"the helper process ended with code {code:#x}. {text}".strip()


def _end(process: "subprocess.Popen[bytes]") -> None:
    assert process.stdin is not None and process.stdout is not None
    try:
        process.stdin.close()  # the helper ends when nobody can ask any more
    except OSError:
        pass
    try:
        process.wait(timeout=1)
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait()
    # Last, because this waits for a thread that is still reading an answer.
    process.stdout.close()


def _start(question: str, *args: Any) -> Tuple[Helper, Any]:
    """A new helper and its answer to the first question.

    Tried twice: Intel's driver of June 2023 starts up with a wrong limit in about
    two processes of a hundred, on which OpenVINO divides by zero.
    """
    for last_try in (False, True):
        helper = Helper()
        try:
            return helper, helper.ask(question, *args)
        except Exception as exc:
            helper.close()
            if last_try or not isinstance(exc, HelperLost):
                raise
            logger.info("Trying the Intel graphics again: %s", exc)
    raise AssertionError("not reached")


class Network:
    """A network on the Intel graphics, in a helper process of its own.

    ``builder`` ("module:function") is called there with ``args`` and returns the
    OpenVINO model. It works on one input at a time, all of the same shape. If the
    helper is lost, a new one takes over once per call.
    """

    def __init__(self, gpu: IntelGpu, builder: str, *args: Any):
        self._question = ("load", gpu.device, builder, *args)
        self._helper, _ = _start(*self._question)

    def __call__(self, batch: np.ndarray) -> np.ndarray:
        try:
            answer = self._helper.ask("run", batch)
        except HelperLost as exc:
            logger.warning("Starting the work on the Intel graphics again: %s", exc)
            self._helper, _ = _start(*self._question)
            answer = self._helper.ask("run", batch)
        result: np.ndarray = answer
        return result

    def close(self) -> None:
        self._helper.close()


_looking = threading.Lock()


def find() -> Optional[IntelGpu]:
    """The Intel graphics of this computer, or None if they cannot be used."""
    with _looking:  # the app asks from two threads at its start
        return _find()


@lru_cache(maxsize=1)
def _find() -> Optional[IntelGpu]:
    if importlib.util.find_spec("openvino") is None:  # macOS
        return None
    try:
        helper, answer = _start("find")
    except Exception as exc:
        # Computers without any graphics driver end up here too.
        level = logging.WARNING if isinstance(exc, HelperLost) else logging.INFO
        logger.log(level, "Intel graphics cannot be used: %s", exc)
        return None
    helper.close()
    if answer is None:
        return None
    gpu = IntelGpu(*answer)
    logger.info("Found %s", gpu)
    return gpu
