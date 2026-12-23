"""Everything the app does, independent of how the interface reaches it.

``AppCore`` owns the staged files, the job queue with its single worker, the
model downloads, the saved results and the settings. The HTTP layer
(``speech_app.server``) only translates requests into calls on it.

Jobs run one at a time on one worker thread. The models stay loaded between
jobs and are only swapped when the next job asks for different ones.
"""

from __future__ import annotations

import json
import logging
import queue
import shutil
import subprocess
import sys
import threading
import time
import uuid
import webbrowser
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Protocol

from speech_pipeline import __version__, catalog, intel
from speech_pipeline.audio import (
    AUDIO_EXTENSIONS,
    MEDIA_EXTENSIONS,
    VIDEO_EXTENSIONS,
    decode,
    probe,
    write_m4a,
)
from speech_pipeline.config import (
    MODE_DIARIZE,
    MODE_OUTPUT_FORMATS,
    PIPELINE_MODES,
    Config,
)
from speech_pipeline.engines.base import Cancelled
from speech_pipeline.export import default_output_path, file_extension, file_name, render
from speech_pipeline.models import SpeakerSegment, TranscriptionResult
from speech_pipeline.store import (
    DownloadCancelled,
    DownloadError,
    ModelNotInstalled,
    ModelStore,
    store_summary,
)

from . import APP_NAME, graphics, nvidia, paths, updates
from . import settings as settings_module
from .keep_awake import keep_awake

logger = logging.getLogger(__name__)

QUEUED, RUNNING, DONE, ERROR, CANCELLED = "queued", "running", "done", "error", "cancelled"

STAGE_LABELS = {
    "load": "Loading models",
    "decode": "Reading audio",
    "diarize": "Finding speakers",
    "transcribe": "Transcribing",
    "finish": "Finishing",
}

# In the app a speaker's segment ends at a sentence end once it is this long,
# so a long monologue becomes paragraphs that can each be clicked and played.
PARAGRAPH_SECONDS = 45.0

_EXTERNAL_LINKS = ("https://huggingface.co/", "https://github.com/")


class UserError(Exception):
    """A problem to show to the user as is."""


class Dialogs(Protocol):
    """File dialogs of the operating system; absent when running in a browser."""

    def open_files(self) -> List[str]:
        raise NotImplementedError

    def choose_folder(self) -> Optional[str]:
        raise NotImplementedError

    def save_file(self, suggested_name: str) -> Optional[str]:
        raise NotImplementedError


@dataclass
class Job:
    id: str
    path: str
    name: str
    options: Dict[str, Any]
    status: str = QUEUED
    stage: str = ""
    progress: float = 0.0
    error: str = ""
    created: float = 0.0
    started: Optional[float] = None
    finished: Optional[float] = None
    duration: float = 0.0
    kind: str = "audio"
    uploaded: bool = False
    has_audio: bool = False
    summary: Dict[str, Any] = field(default_factory=dict)
    cancel: threading.Event = field(default_factory=threading.Event, repr=False, compare=False)

    def public(self) -> Dict[str, Any]:
        # Not dataclasses.asdict: it would try to copy the cancel event.
        data = {f.name: getattr(self, f.name) for f in fields(self) if f.name != "cancel"}
        data["options"] = dict(self.options)
        data["summary"] = dict(self.summary)
        data["stage_label"] = STAGE_LABELS.get(self.stage, "")
        # A model call cannot be interrupted midway, so stopping can take a moment.
        data["stopping"] = self.status == RUNNING and self.cancel.is_set()
        return data


@dataclass
class Download:
    model_id: str
    state: str = "downloading"  # downloading, error
    done: int = 0
    total: int = 0
    error: str = ""
    cancel: threading.Event = field(default_factory=threading.Event, repr=False)

    def public(self) -> Dict[str, Any]:
        return {"state": self.state, "done": self.done, "total": self.total, "error": self.error}


def _result_to_data(result: TranscriptionResult, offset: float) -> Dict[str, Any]:
    return {
        "segments": [
            {
                "start": s.start,
                "end": s.end,
                "speaker": s.speaker,
                "text": s.text or "",
                "confidence": s.confidence,
            }
            for s in result.segments
            if s.text
        ],
        "speakers": list(result.speakers),
        "total_duration": result.total_duration,
        "language": result.language,
        "language_probability": result.language_probability,
        "offset": offset,
    }


def _data_to_result(data: Dict[str, Any]) -> TranscriptionResult:
    return TranscriptionResult(
        segments=[
            SpeakerSegment(
                start=float(s["start"]),
                end=float(s["end"]),
                speaker=s.get("speaker"),
                text=s.get("text"),
                confidence=s.get("confidence"),
            )
            for s in data.get("segments", [])
        ],
        total_duration=float(data.get("total_duration", 0.0)),
        speakers=list(data.get("speakers", [])),
        language=data.get("language"),
        language_probability=data.get("language_probability"),
    )


class AppCore:
    def __init__(self, dialogs: Optional[Dialogs] = None):
        self.dialogs = dialogs
        # Set once the app window runs; None when this build cannot update itself.
        self.updater: updates.SparkleUpdater | updates.WinSparkleUpdater | None = None
        self._updating = False
        self.settings = settings_module.load(paths.settings_file())
        self.store = ModelStore(
            models_dir=paths.models_dir(), bundled_dirs=paths.bundled_model_dirs()
        )
        # Restarts the app; set once the app window runs.
        self.restarter: Optional[Callable[[], None]] = None
        self._lock = threading.RLock()
        self._changed = threading.Condition(self._lock)
        self._rev = 1
        self.nvidia = nvidia.Addon(
            paths.nvidia_dir(), nvidia.load_info(paths.nvidia_info_file()), self._notify
        )
        # Set once it is decided which PyTorch this run uses. Nothing may
        # import torch before that.
        self._torch_chosen = threading.Event()
        self._staged: List[Dict[str, Any]] = []
        self._jobs: Dict[str, Job] = {}
        self._downloads: Dict[str, Download] = {}
        self._model_rows: Optional[List[Dict[str, Any]]] = None
        self._devices: Optional[List[str]] = None
        self._graphics: List[Dict[str, Any]] = []  # what is built in, usable or not
        self._device_names: Dict[str, str] = {}
        self._queue: "queue.Queue[str]" = queue.Queue()
        self._pipeline: Any = None
        # Held by the worker while a job uses the loaded models.
        self._pipeline_busy = threading.Lock()
        self._last_notify = 0.0

        self._load_history()
        threading.Thread(target=self._work, name="jobs", daemon=True).start()
        threading.Thread(target=self._detect_devices, name="devices", daemon=True).start()

    # -- change notification ----------------------------------------------------

    def _notify(self) -> None:
        with self._changed:
            self._rev += 1
            self._changed.notify_all()

    def wait(self, since: int, timeout: float) -> None:
        """Block until something changed after revision ``since``, or the timeout."""
        with self._changed:
            if self._rev <= since:
                self._changed.wait(timeout)

    # -- snapshot for the interface ---------------------------------------------

    def snapshot(self) -> Dict[str, Any]:
        with self._lock:
            models = self._models()
            return {
                "rev": self._rev,
                "app": {
                    "name": APP_NAME,
                    "version": __version__,
                    "platform": sys.platform,
                    "native_dialogs": self.dialogs is not None,
                    "can_update": self.updater is not None,
                    "updating": self._updating,
                    "can_restart": self.restarter is not None and not self._updating,
                    "models_dir": str(self.store.models_dir),
                    "data_dir": str(paths.data_dir()),
                },
                "settings": self.settings.public(),
                "selection": self._selection(models),
                "devices": self._devices,
                "graphics": {"hardware": self._graphics, "names": self._device_names},
                "nvidia": self.nvidia.public(self.settings.nvidia_offer_dismissed),
                "models": models,
                "staged": list(self._staged),
                "jobs": [job.public() for job in reversed(list(self._jobs.values()))],
                "extensions": {
                    "audio": sorted(AUDIO_EXTENSIONS),
                    "video": sorted(VIDEO_EXTENSIONS),
                },
                "modes": {mode: list(MODE_OUTPUT_FORMATS[mode]) for mode in PIPELINE_MODES},
            }

    def _models(self) -> List[Dict[str, Any]]:
        if self._model_rows is None:
            self._model_rows = store_summary(self.store)
        rows = []
        for row in self._model_rows:
            download = self._downloads.get(str(row["id"]))
            rows.append({**row, "download": download.public() if download else None})
        return rows

    def refresh_models(self) -> None:
        with self._lock:
            self._model_rows = None
        self._notify()

    def _selection(self, models: List[Dict[str, Any]]) -> Dict[str, str]:
        """The models preselected on the main screen: the last ones used if they
        are still installed, otherwise the best installed one of each kind."""

        def pick(kind: str, remembered: str) -> str:
            installed = [m for m in models if m["kind"] == kind and m["installed"]]
            if any(m["id"] == remembered for m in installed):
                return remembered
            installed.sort(key=lambda m: (not m["recommended"], -m["accuracy"]))
            return installed[0]["id"] if installed else ""

        return {
            "asr_model": pick(catalog.ASR, self.settings.asr_model),
            "diarization_model": pick(catalog.DIARIZATION, self.settings.diarization_model),
        }

    def _detect_devices(self) -> None:
        self._graphics = graphics.detect()
        try:
            self.nvidia.prepare()
        except Exception:  # the built-in PyTorch still works
            logger.exception("The NVIDIA add-on is unavailable")
        self._torch_chosen.set()
        self._notify()
        try:
            from speech_pipeline.devices import available_devices

            devices = list(available_devices())
        except Exception as exc:  # the app still works on the CPU
            logger.warning("Could not detect devices: %s", exc)
            devices = ["cpu"]
        names = self._names_of(devices)
        with self._lock:
            self._devices, self._device_names = devices, names
        self._notify()

    def _names_of(self, devices: List[str]) -> Dict[str, str]:
        """What the graphics are called that the models can run on."""
        names = {}
        try:
            if "cuda" in devices:
                import torch

                names["cuda"] = graphics.clean_name(torch.cuda.get_device_name(0))
            gpu = intel.find() if "intel" in devices else None
            if gpu is not None:
                names["intel"] = graphics.clean_name(gpu.name)
            if "mps" in devices and self._graphics:
                names["mps"] = f"{self._graphics[0]['name']} graphics"
        except Exception as exc:  # the interface has general names too
            logger.warning("Could not get the names of the graphics: %s", exc)
        return names

    # -- settings ---------------------------------------------------------------

    def update_settings(self, changes: Dict[str, Any]) -> None:
        with self._lock:
            self.settings.update(changes)
            settings_module.save(self.settings, paths.settings_file())
        self._notify()

    # -- staged files -----------------------------------------------------------

    def stage_files(self, file_paths: List[str], uploaded: bool = False) -> None:
        """Add files to the list waiting for "Start". Unreadable ones are kept
        in the list with the reason, so the user sees what happened to them."""
        entries: List[Dict[str, Any]] = []
        for raw in file_paths:
            path = Path(raw).expanduser()
            if path.is_dir():
                children = sorted(
                    p
                    for p in path.iterdir()
                    if p.is_file() and p.suffix.lower() in MEDIA_EXTENSIONS
                )
                entries.extend(self._stage_entry(child, uploaded) for child in children)
            else:
                entries.append(self._stage_entry(path, uploaded))
        with self._lock:
            known = {item["path"] for item in self._staged}
            self._staged.extend(e for e in entries if e["path"] not in known)
        self._notify()

    @staticmethod
    def _stage_entry(path: Path, uploaded: bool) -> Dict[str, Any]:
        entry: Dict[str, Any] = {
            "id": uuid.uuid4().hex[:12],
            "path": str(path),
            "name": path.name,
            "kind": "video" if path.suffix.lower() in VIDEO_EXTENSIONS else "audio",
            "duration": 0.0,
            "error": "",
            "uploaded": uploaded,
        }
        try:
            info = probe(path)
            entry["duration"] = info.duration
            entry["kind"] = "video" if info.has_video else "audio"
        except FileNotFoundError:
            entry["error"] = "File not found."
        except ValueError as exc:
            message = str(exc)
            if "Unsupported media extension" in message:
                entry["error"] = "This file type is not supported."
            elif "No audio track" in message:
                entry["error"] = "This file has no audio track."
            else:
                entry["error"] = "This file could not be read. It may be damaged."
        return entry

    def unstage(self, staged_id: Optional[str] = None) -> None:
        with self._lock:
            removed = [s for s in self._staged if staged_id is None or s["id"] == staged_id]
            self._staged = [s for s in self._staged if s not in removed]
        for item in removed:
            if item["uploaded"]:
                self._delete_upload(item["path"])
        self._notify()

    @staticmethod
    def _delete_upload(path: str) -> None:
        folder = Path(path).parent
        if folder.parent == paths.uploads_dir():
            shutil.rmtree(folder, ignore_errors=True)

    # -- jobs -------------------------------------------------------------------

    def _check_options(self, raw: Dict[str, Any]) -> Dict[str, Any]:
        mode = str(raw.get("mode") or self.settings.mode)
        if mode not in PIPELINE_MODES:
            raise UserError("Choose what you need: text, timestamps or speakers.")

        def model(key: str, kind: str, missing: str) -> catalog.ModelSpec:
            name = str(raw.get(key) or "")
            if not name:
                raise UserError(missing)
            try:
                spec = catalog.get(name, kind)
            except ValueError as exc:
                raise UserError(str(exc)) from exc
            if self.store.find(spec) is None:
                raise UserError(f"{spec.name} is not downloaded yet. Get it on the Models page.")
            return spec

        asr = model("asr_model", catalog.ASR, "Download a speech model first, on the Models page.")
        options: Dict[str, Any] = {"mode": mode, "asr_model": asr.id, "diarization_model": None}
        if mode == MODE_DIARIZE:
            diarizer = model(
                "diarization_model",
                catalog.DIARIZATION,
                "Telling speakers apart needs a speaker model. Download one on the Models page.",
            )
            options["diarization_model"] = diarizer.id

        language = str(raw.get("language") or "auto").lower()
        if language != "auto" and asr.languages and language not in asr.languages:
            raise UserError(
                f"{asr.name} does not support that language. Pick another model or language."
            )
        options["language"] = None if language == "auto" else language

        def whole(key: str) -> Optional[int]:
            value = raw.get(key)
            if value in (None, ""):
                return None
            try:
                number = int(value)
            except (TypeError, ValueError):
                raise UserError("The number of speakers must be a whole number.") from None
            if number < 1:
                raise UserError("The number of speakers must be at least 1.")
            return number

        options["min_speakers"], options["max_speakers"] = whole("min_speakers"), whole(
            "max_speakers"
        )
        low, high = options["min_speakers"], options["max_speakers"]
        if low is not None and high is not None and low > high:
            raise UserError("The smallest number of speakers is larger than the largest.")

        def seconds(key: str, minimum: float) -> Optional[float]:
            value = raw.get(key)
            if value in (None, ""):
                return None
            try:
                number = float(value)
            except (TypeError, ValueError):
                raise UserError("Start and length must be times.") from None
            if number < minimum:
                raise UserError("Start and length cannot be negative.")
            return number

        options["start"] = seconds("start", 0.0) or 0.0
        duration = seconds("duration", 0.0)
        options["duration"] = duration if duration else None

        # Without a choice for this job, the one in the settings counts.
        device = str(raw.get("device") or self.settings.device).lower()
        if device != "auto" and self._devices is not None and device not in self._devices:
            if raw.get("device"):
                raise UserError("That processor option is not available on this computer.")
            device = "auto"  # the settings can name a card that is gone
        options["device"] = device
        options["apple_gpu"] = bool(self.settings.whisper_apple_gpu)
        options["speaker_label"] = str(raw.get("speaker_label") or "Speaker").strip() or "Speaker"
        return options

    def start(self, raw_options: Dict[str, Any]) -> int:
        """Queue every readable staged file with the given options."""
        options = self._check_options(raw_options)
        with self._lock:
            self._allow_new_work()
            ready = [s for s in self._staged if not s["error"]]
            if not ready:
                raise UserError("Add an audio or video file first.")
            self._staged = [s for s in self._staged if s["error"]]
            for item in ready:
                job = Job(
                    id=uuid.uuid4().hex[:12],
                    path=item["path"],
                    name=item["name"],
                    options=dict(options),
                    created=time.time(),
                    duration=item["duration"],
                    kind=item["kind"],
                    uploaded=item["uploaded"],
                )
                self._jobs[job.id] = job
                self._queue.put(job.id)
            self.settings.update(
                {
                    "mode": options["mode"],
                    "asr_model": options["asr_model"],
                    "diarization_model": options["diarization_model"]
                    or self.settings.diarization_model,
                    "language": options["language"] or "auto",
                    "speaker_label": options["speaker_label"],
                }
            )
            settings_module.save(self.settings, paths.settings_file())
        self._notify()
        return len(ready)

    def _job(self, job_id: str) -> Job:
        job = self._jobs.get(job_id)
        if job is None:
            raise UserError("That item no longer exists.")
        return job

    def cancel_job(self, job_id: str) -> None:
        with self._lock:
            job = self._job(job_id)
            job.cancel.set()
            if job.status == QUEUED:
                job.status, job.finished = CANCELLED, time.time()
                self._save_job(job)
        self._notify()

    def retry_job(self, job_id: str) -> None:
        with self._lock:
            self._allow_new_work()
            job = self._job(job_id)
            if job.status not in (ERROR, CANCELLED):
                return
            if not Path(job.path).is_file():
                raise UserError("The original file is no longer where it was.")
            job.cancel = threading.Event()
            job.status, job.stage, job.progress, job.error = QUEUED, "", 0.0, ""
            job.started = job.finished = None
            self._queue.put(job.id)
        self._notify()

    def remove_job(self, job_id: str) -> None:
        with self._lock:
            job = self._job(job_id)
            if job.status == RUNNING:
                raise UserError("Stop this item before removing it.")
            job.cancel.set()
            del self._jobs[job_id]
            for suffix in (".json", ".m4a"):
                (paths.history_dir() / f"{job_id}{suffix}").unlink(missing_ok=True)
            if job.uploaded:
                self._delete_upload(job.path)
        self._notify()

    def clear_finished(self) -> None:
        with self._lock:
            finished = [j.id for j in self._jobs.values() if j.status in (DONE, ERROR, CANCELLED)]
        for job_id in finished:
            self.remove_job(job_id)

    # -- the worker -------------------------------------------------------------

    def _work(self) -> None:
        while True:
            job_id = self._queue.get()
            with self._lock:
                job = self._jobs.get(job_id)
                if job is None or job.status != QUEUED:
                    continue
                job.status, job.started, job.stage = RUNNING, time.time(), "load"
            self._notify()
            try:
                with self._pipeline_busy, keep_awake("Transcribing a recording"):
                    self._run(job)
            except Cancelled:
                self._finish(job, CANCELLED)
            except (UserError, ModelNotInstalled) as exc:
                self._finish(job, ERROR, str(exc))
            except (ValueError, FileNotFoundError) as exc:
                self._finish(job, ERROR, str(exc))
            except Exception as exc:
                logger.exception("Job %s failed", job.id)
                self._finish(job, ERROR, f"Something went wrong: {exc}")

    def _finish(self, job: Job, status: str, error: str = "") -> None:
        with self._lock:
            job.status, job.error, job.finished = status, error, time.time()
            if status == DONE:
                job.progress = 1.0
            if job.id in self._jobs:
                self._save_job(job)
        self._notify()

    def _progress(self, job: Job) -> Callable[[str, float], None]:
        diarize = job.options["mode"] == MODE_DIARIZE
        shares = (
            [
                ("load", 0.04),
                ("decode", 0.06),
                ("diarize", 0.30),
                ("transcribe", 0.58),
                ("finish", 0.02),
            ]
            if diarize
            else [("load", 0.04), ("decode", 0.06), ("transcribe", 0.88), ("finish", 0.02)]
        )
        starts, total = {}, 0.0
        for name, share in shares:
            starts[name] = (total, share)
            total += share

        def report(stage: str, fraction: float) -> None:
            if stage not in starts:
                return
            begin, share = starts[stage]
            value = begin + share * max(0.0, min(1.0, fraction))
            now = time.monotonic()
            with self._lock:
                stage_changed = stage != job.stage
                job.stage = stage
                job.progress = max(job.progress, value)
            # A few updates per second are plenty for a progress bar.
            if stage_changed or now - self._last_notify > 0.25:
                self._last_notify = now
                self._notify()

        return report

    def _pipeline_for(self, options: Dict[str, Any]) -> Any:
        from speech_pipeline.devices import resolve_device
        from speech_pipeline.pipeline import SpeechPipeline

        device = options["device"]
        try:
            resolve_device(device)
        except ValueError as exc:  # chosen when the computer still had it
            logger.warning("%s Using the best device instead.", exc)
            device = "auto"
        models = {
            "asr_model": options["asr_model"],
            "diarization_model": options["diarization_model"],
            "mode": options["mode"],
        }
        engine_options = {"apple_gpu": True} if options.get("apple_gpu") else {}
        if self._pipeline is None:
            config = Config(
                mode=options["mode"],
                asr_model=options["asr_model"],
                engine_options=engine_options,
            )
            if options["diarization_model"]:
                config.diarization_model = options["diarization_model"]
            self._pipeline = SpeechPipeline(
                config=config, device=device, store=self.store, load=False
            )
        else:
            self._pipeline.config.engine_options = engine_options
            self._pipeline.configure(device=device, load=False, **models)
        config = self._pipeline.config
        config.speaker_labels = options["speaker_label"]
        config.max_segment_seconds = PARAGRAPH_SECONDS
        return self._pipeline

    def _run(self, job: Job) -> None:
        options = job.options
        report = self._progress(job)
        cancelled = job.cancel.is_set
        source = Path(job.path)
        if not source.is_file():
            raise UserError("The file is no longer where it was.")

        self._torch_chosen.wait()
        pipeline = self._pipeline_for(options)
        pipeline.load(report)
        if cancelled():
            raise Cancelled()

        try:
            audio = decode(
                source,
                start=options["start"],
                duration=options["duration"],
                progress=lambda fraction: report("decode", fraction),
                cancelled=cancelled,
            )
        except InterruptedError as exc:
            raise Cancelled() from exc

        result = pipeline.process_audio(
            audio,
            min_speakers=options["min_speakers"],
            max_speakers=options["max_speakers"],
            language=options["language"],
            source_name=job.name,
            on_progress=report,
            cancelled=cancelled,
        )
        if cancelled():
            raise Cancelled()

        data = _result_to_data(result, audio.offset)
        has_audio = False
        if self.settings.keep_preview_audio:
            try:
                write_m4a(audio, paths.history_dir() / f"{job.id}.m4a")
                has_audio = True
            except Exception as exc:  # playback is a convenience, never fail a job on it
                logger.warning("Could not save preview audio: %s", exc)

        saved_to = ""
        if self.settings.auto_save and not (job.uploaded and not self.settings.auto_save_folder):
            try:
                saved_to = str(self._auto_save(job, result))
            except OSError as exc:
                logger.warning("Auto-save failed: %s", exc)

        # Says which models did not use the Intel graphics.
        engines = (pipeline.transcriber, pipeline.diarizer)
        notes = [e.device_note for e in engines if e is not None and e.device == "intel"]
        with self._lock:
            job.has_audio = has_audio
            job.duration = job.duration or audio.duration
            job.summary = {
                "segments": len(data["segments"]),
                "speakers": len(result.speakers),
                "language": result.language,
                "saved_to": saved_to,
                "note": " ".join(note for note in notes if note),
                "seconds": round(time.time() - (job.started or time.time()), 1),
            }
            self._write_history(job, data)
        self._finish(job, DONE)

    def _auto_save(self, job: Job, result: TranscriptionResult) -> Path:
        fmt = self.settings.auto_save_format
        if fmt not in MODE_OUTPUT_FORMATS[job.options["mode"]]:
            fmt = MODE_OUTPUT_FORMATS[job.options["mode"]][0]
        target = default_output_path(
            Path(job.path).with_name(job.name), fmt, self.settings.auto_save_folder or None
        )
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(render(result, fmt), encoding="utf-8")
        return target

    # -- saved results ----------------------------------------------------------

    def _history_file(self, job_id: str) -> Path:
        return paths.history_dir() / f"{job_id}.json"

    def _write_history(self, job: Job, result: Optional[Dict[str, Any]]) -> None:
        target = self._history_file(job.id)
        temporary = target.with_suffix(".tmp")
        temporary.write_text(
            json.dumps({"job": job.public(), "result": result}, ensure_ascii=False),
            encoding="utf-8",
        )
        temporary.replace(target)

    def _save_job(self, job: Job) -> None:
        """Store a job's state, keeping the result that is already on disk."""
        result = None
        try:
            result = json.loads(self._history_file(job.id).read_text(encoding="utf-8")).get(
                "result"
            )
        except (OSError, ValueError):
            pass
        if job.status != DONE:
            result = None
        self._write_history(job, result)

    def _load_history(self) -> None:
        loaded = []
        for file in paths.history_dir().glob("*.json"):
            try:
                raw = json.loads(file.read_text(encoding="utf-8"))["job"]
                for derived in ("stage_label", "stopping"):
                    raw.pop(derived, None)
                job = Job(**raw)
            except Exception as exc:
                logger.warning("Skipping unreadable history file %s: %s", file.name, exc)
                continue
            if job.status in (QUEUED, RUNNING):
                # The app was closed in the middle of this one.
                job.status, job.error = CANCELLED, ""
            loaded.append(job)
        for job in sorted(loaded, key=lambda j: j.created):
            self._jobs[job.id] = job

    def result(self, job_id: str) -> Dict[str, Any]:
        with self._lock:
            job = self._job(job_id)
            try:
                raw = json.loads(self._history_file(job_id).read_text(encoding="utf-8"))
            except (OSError, ValueError):
                raw = {}
            data = raw.get("result")
            if job.status != DONE or not data:
                raise UserError("This item has no result yet.")
            return {
                "job": job.public(),
                "result": data,
                "formats": list(MODE_OUTPUT_FORMATS[job.options["mode"]]),
            }

    def audio_file(self, job_id: str) -> Optional[Path]:
        target = paths.history_dir() / f"{job_id}.m4a"
        return target if job_id in self._jobs and target.is_file() else None

    def rename_speaker(self, job_id: str, old: str, new: str) -> None:
        new = " ".join(new.split())
        if not new:
            raise UserError("A speaker needs a name.")
        with self._lock:
            job = self._job(job_id)
            data = self.result(job_id)["result"]
            if old not in data["speakers"]:
                raise UserError("That speaker is not in this transcript.")
            for segment in data["segments"]:
                if segment["speaker"] == old:
                    segment["speaker"] = new
            # Keep the order, so every speaker keeps their colour. Giving two
            # speakers the same name merges them.
            renamed = [new if s == old else s for s in data["speakers"]]
            data["speakers"] = list(dict.fromkeys(renamed))
            job.summary["speakers"] = len(data["speakers"])
            self._write_history(job, data)
        self._notify()

    def export_text(self, job_id: str, fmt: str) -> Dict[str, str]:
        loaded = self.result(job_id)
        if fmt not in loaded["formats"]:
            raise UserError("That format is not available for this result.")
        name = file_name(Path(loaded["job"]["name"]).stem, fmt)
        return {"name": name, "text": render(_data_to_result(loaded["result"]), fmt)}

    def export_to_file(self, job_id: str, fmt: str, target: Optional[str] = None) -> Optional[str]:
        """Save one result. Without ``target`` the system's save dialog asks."""
        exported = self.export_text(job_id, fmt)
        if target is None:
            if self.dialogs is None:
                raise UserError("Choosing a location is not available here.")
            target = self.dialogs.save_file(exported["name"])
            if not target:
                return None
        path = Path(target)
        if path.suffix.lower() != file_extension(fmt):
            path = path.with_name(path.name + file_extension(fmt))
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(exported["text"], encoding="utf-8")
        except OSError as exc:
            raise UserError(f"Could not save the file: {exc.strerror or exc}") from exc
        return str(path)

    def export_all(self, fmt: str, folder: Optional[str] = None) -> Dict[str, Any]:
        """Save every finished result into one folder."""
        if folder is None:
            if self.dialogs is None:
                raise UserError("Choosing a folder is not available here.")
            folder = self.dialogs.choose_folder()
            if not folder:
                return {"saved": 0, "folder": None}
        with self._lock:
            finished = [j for j in self._jobs.values() if j.status == DONE]
        saved, used = 0, set()
        for job in finished:
            job_format = fmt if fmt in MODE_OUTPUT_FORMATS[job.options["mode"]] else "txt"
            stem, candidate, index = Path(job.name).stem, "", 1
            while not candidate or candidate.casefold() in used:
                candidate = file_name(stem if index == 1 else f"{stem}-{index}", job_format)
                index += 1
            used.add(candidate.casefold())
            self.export_to_file(job.id, job_format, str(Path(folder) / candidate))
            saved += 1
        return {"saved": saved, "folder": folder}

    # -- models -----------------------------------------------------------------

    def download_model(self, model_id: str, token: Optional[str] = None) -> None:
        try:
            spec = catalog.get(model_id)
        except ValueError as exc:
            raise UserError(str(exc)) from exc
        with self._lock:
            self._allow_new_work()
            if token:
                self.settings.update({"huggingface_token": token})
                settings_module.save(self.settings, paths.settings_file())
            active = self._downloads.get(spec.id)
            if active is not None and active.state == "downloading":
                return
            if self.store.find(spec) is not None:
                return
            if spec.gated and not self.settings.huggingface_token:
                raise UserError(
                    f"{spec.name} needs a Hugging Face access token. Accept its terms on "
                    "Hugging Face, then paste a token."
                )
            download = Download(spec.id, total=spec.size_bytes)
            self._downloads[spec.id] = download
        threading.Thread(
            target=self._download, args=(spec, download), name=f"download-{spec.id}", daemon=True
        ).start()
        self._notify()

    def _download(self, spec: catalog.ModelSpec, download: Download) -> None:
        last = 0.0

        def progress(done: int, total: int) -> None:
            nonlocal last
            download.done, download.total = done, total or download.total
            now = time.monotonic()
            if now - last > 0.3:
                last = now
                self._notify()

        try:
            with keep_awake("Downloading a model"):
                self.store.download(
                    spec,
                    token=self.settings.huggingface_token if spec.gated else None,
                    progress=progress,
                    cancel=download.cancel,
                )
        except DownloadCancelled:
            with self._lock:
                self._downloads.pop(spec.id, None)
        except DownloadError as exc:
            download.state, download.error = "error", str(exc)
        except Exception as exc:
            logger.exception("Download of %s failed", spec.id)
            download.state, download.error = "error", f"The download failed: {exc}"
        else:
            with self._lock:
                self._downloads.pop(spec.id, None)
        self.refresh_models()

    def cancel_download(self, model_id: str) -> None:
        with self._lock:
            download = self._downloads.get(model_id)
            if download is None:
                return
            if download.state == "error":
                del self._downloads[model_id]
            else:
                download.cancel.set()
        self._notify()

    def remove_model(self, model_id: str) -> None:
        try:
            spec = catalog.get(model_id)
        except ValueError as exc:
            raise UserError(str(exc)) from exc
        with self._lock:
            busy = any(
                job.status in (QUEUED, RUNNING)
                and model_id in (job.options.get("asr_model"), job.options.get("diarization_model"))
                for job in self._jobs.values()
            )
            if busy:
                raise UserError("This model is in use. Wait for the current items to finish.")
            found = self.store.find(spec)
            if found is not None and not found.removable:
                raise UserError("This copy belongs to another program or to the app itself.")
            # Let go of the loaded models first, so their files are free to
            # delete. If a job is running, it uses other models (checked above)
            # and this one is not loaded.
            if self._pipeline is not None and self._pipeline_busy.acquire(blocking=False):
                try:
                    self._pipeline.close()
                finally:
                    self._pipeline_busy.release()
            self.store.remove(spec)
        self.refresh_models()

    # -- updates ------------------------------------------------------------------

    def busy(self) -> bool:
        """Whether quitting now would interrupt a transcription or a download."""
        with self._lock:
            return (
                any(job.status in (QUEUED, RUNNING) for job in self._jobs.values())
                or any(download.state == "downloading" for download in self._downloads.values())
                or self.nvidia.installing
            )

    def check_for_updates(self) -> None:
        """Look for a new version, or open the releases page if this build cannot."""
        if self.updater is None:
            webbrowser.open(updates.RELEASES_URL)
        elif not isinstance(self.updater, updates.WinSparkleUpdater) and self.busy():
            # Installing an update restarts the app.
            raise UserError("Wait for the current items to finish, then check for updates.")
        else:
            self.updater.check()

    def wait_for_update(self) -> None:
        """After the user accepts the Windows installer, finish the existing queue."""
        with self._changed:
            self._updating = True
            self._notify()
            self._changed.wait_for(lambda: not self.busy())

    def _allow_new_work(self) -> None:
        if self._updating:
            raise UserError("Wait for the update to finish and the app to reopen.")

    # -- the NVIDIA add-on ----------------------------------------------------------

    def install_nvidia(self) -> None:
        with self._lock:
            self._allow_new_work()
            if not self.nvidia.install():
                raise UserError("The NVIDIA add-on cannot be installed now.")

    def dismiss_nvidia(self) -> None:
        self.update_settings({"nvidia_offer_dismissed": True})

    def remove_nvidia(self) -> None:
        try:
            self.nvidia.remove()
        except OSError as exc:
            raise UserError(f"Could not delete the add-on: {exc.strerror or exc}") from exc
        self.dismiss_nvidia()  # whoever removes it does not want to be asked again

    def restart(self) -> None:
        self._allow_new_work()
        if self.restarter is None:
            raise UserError("Close the app and open it again.")
        if self.busy():
            raise UserError("Wait for the current items to finish, then restart the app.")
        self.restarter()

    # -- the system -------------------------------------------------------------

    def reveal(self, target: str) -> None:
        """Show a file or folder in Finder / Explorer / the file manager."""
        path = Path(target)
        if not path.exists():
            raise UserError("That file is no longer there.")
        if sys.platform == "darwin":
            command = ["open", "-R", str(path)] if path.is_file() else ["open", str(path)]
        elif sys.platform == "win32":
            command = ["explorer", f"/select,{path}"] if path.is_file() else ["explorer", str(path)]
        else:
            command = ["xdg-open", str(path if path.is_dir() else path.parent)]
        subprocess.Popen(command, stdin=subprocess.DEVNULL)

    def open_link(self, url: str) -> None:
        allowed = set(_EXTERNAL_LINKS)
        allowed.update(spec.license_url for spec in catalog.all_models())
        if not any(url.startswith(prefix) for prefix in allowed):
            raise UserError("That link cannot be opened from here.")
        webbrowser.open(url)

    def notices(self) -> str:
        file = paths.resource_dir() / "THIRD_PARTY_NOTICES.md"
        try:
            return file.read_text(encoding="utf-8")
        except OSError:
            return ""
