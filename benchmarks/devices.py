"""Compare the devices of this computer on a recording of yours.

    uv run python benchmarks/devices.py recording.wav
    uv run python benchmarks/devices.py recording.wav --seconds 120 --devices cpu intel

Loading is timed apart from the work, because the app loads a model once and keeps
it. Every model is loaded once before, so the order of the devices does not matter.
Close other programs first, and plug in a laptop. The last column says how far the
result is from that of the first device: the share of words that differ, apart from
capitals and punctuation, or the share of the time given to another speaker.

``--save`` writes the results as JSON, to compare them with a reference.
"""

from __future__ import annotations

import argparse
import difflib
import gc
import json
import re
import statistics
import time
from pathlib import Path
from typing import Any, List, Tuple

from speech_pipeline import catalog, engines
from speech_pipeline.audio import Audio, decode
from speech_pipeline.devices import available_devices
from speech_pipeline.engines.base import Transcriber
from speech_pipeline.store import ModelStore

Result = List[Tuple[float, float, str]]  # start, end, and a text or a speaker


def run(engine: Any, audio: Audio) -> Result:
    if isinstance(engine, Transcriber):
        return [(s.start, s.end, s.text) for s in engine.transcribe(audio).segments]
    return [(t.start, t.end, t.speaker) for t in engine.diarize(audio).turns]


def difference(kind: str, first: Result, other: Result) -> float:
    if kind == catalog.ASR:
        a, b = (
            re.findall(r"[\w']+", " ".join(row[2] for row in rows).lower())
            for rows in (first, other)
        )
        same = sum(
            m.size
            for m in difflib.SequenceMatcher(None, a, b, autojunk=False).get_matching_blocks()
        )
        return 1 - 2 * same / (len(a) + len(b)) if a or b else 0.0

    from pyannote.core import Annotation, Segment
    from pyannote.metrics.diarization import DiarizationErrorRate

    annotations = []
    for rows in (first, other):
        annotations.append(Annotation())
        for number, (start, end, speaker) in enumerate(rows):
            annotations[-1][Segment(start, end), number] = speaker
    return float(DiarizationErrorRate()(*annotations))


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare the devices of this computer.")
    parser.add_argument("recording", type=Path)
    parser.add_argument("--seconds", type=float, help="use only the start of the recording")
    parser.add_argument("--models", nargs="+", metavar="MODEL", help="default: all installed")
    parser.add_argument("--devices", nargs="+", metavar="DEVICE", help="default: all available")
    parser.add_argument("--repeat", type=int, default=1, help="report the middle of several runs")
    parser.add_argument("--save", type=Path, metavar="FOLDER", help="write the results here")
    options = parser.parse_args()

    store = ModelStore()
    specs = [
        spec
        for spec in catalog.all_models()
        if (spec.id in options.models if options.models else store.find(spec) is not None)
    ]
    audio = decode(options.recording, duration=options.seconds)
    print(f"{audio.duration:.0f} seconds of {options.recording.name}\n")
    print(f"{'model':<26}{'device':<8}{'load':>7}{'run':>9}{'speed':>9}{'differs':>9}")
    for spec in specs:
        first = None
        listed = options.devices or available_devices()
        for device in listed:
            engine = engines.create(spec, store.require(spec), device, {})
            engine.load()
            engine.close()
        for device in listed:
            started = time.perf_counter()
            engine = engines.create(spec, store.require(spec), device, {})
            engine.load()
            loading = time.perf_counter() - started
            times = []
            for _ in range(options.repeat):
                started = time.perf_counter()
                result = run(engine, audio)
                times.append(time.perf_counter() - started)
            note = engine.device_note
            engine.close()
            del engine
            gc.collect()

            first = first if first is not None else result
            seconds = statistics.median(times)
            print(
                f"{spec.id:<26}{device:<8}{loading:>6.1f}s{seconds:>8.1f}s"
                f"{audio.duration / seconds:>8.1f}x{difference(spec.kind, first, result):>9.1%}"
                + (f"  {note}" if note else ""),
                flush=True,
            )
            if options.save:
                options.save.mkdir(parents=True, exist_ok=True)
                file = options.save / f"{options.recording.stem}-{spec.id}-{device}.json"
                file.write_text(json.dumps({"seconds": times, "result": result}), encoding="utf-8")


if __name__ == "__main__":
    main()
