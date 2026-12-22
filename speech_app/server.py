"""Local HTTP server behind the app's window.

It listens on 127.0.0.1 only and serves two things: the interface files and
a small JSON API over :class:`~speech_app.core.AppCore`.

Other programs and web pages on the same computer must not be able to drive
the app (it reads and writes the user's files), so every request needs the
session cookie. The window gets it by opening the start URL, which carries a
random key generated at launch. The ``Host`` header is checked as well, which
stops a web page from reaching the server through a look-alike host name.
"""

from __future__ import annotations

import json
import logging
import mimetypes
import re
import secrets
import shutil
import threading
import uuid
from http import HTTPStatus
from http.cookies import SimpleCookie
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple
from urllib.parse import parse_qs, urlsplit

from . import paths
from .core import AppCore, UserError

logger = logging.getLogger(__name__)

COOKIE = "speech_app_session"
MAX_JSON_BYTES = 1_000_000
LONG_POLL_SECONDS = 25.0

Route = Tuple[str, "re.Pattern[str]", Callable[..., Any]]


class _HTTPServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True


class Server:
    def __init__(self, core: AppCore, port: int = 0, require_session: bool = True):
        self.core = core
        self.key = secrets.token_urlsafe(32)
        self.require_session = require_session
        self.httpd = _HTTPServer(("127.0.0.1", port), self._handler_class())
        self.port = self.httpd.server_address[1]
        self._thread: Optional[threading.Thread] = None

    @property
    def start_url(self) -> str:
        return f"http://127.0.0.1:{self.port}/?k={self.key}"

    def start(self) -> None:
        self._thread = threading.Thread(target=self.httpd.serve_forever, name="http", daemon=True)
        self._thread.start()

    def serve_forever(self) -> None:
        self.httpd.serve_forever()

    def stop(self) -> None:
        self.httpd.shutdown()
        self.httpd.server_close()

    # -- request handling ---------------------------------------------------------

    def _handler_class(self) -> type:
        server = self
        core = self.core

        def body_json(handler: "Handler") -> Dict[str, Any]:
            length = int(handler.headers.get("Content-Length") or 0)
            if length <= 0:
                return {}
            if length > MAX_JSON_BYTES:
                raise UserError("The request is too large.")
            try:
                data = json.loads(handler.rfile.read(length).decode("utf-8"))
            except ValueError:
                raise UserError("The request could not be read.") from None
            if not isinstance(data, dict):
                raise UserError("The request could not be read.")
            return data

        # Each route returns data for a JSON answer, or None once it has
        # written the response itself.

        def get_state(handler: "Handler", query: Dict[str, List[str]]) -> Any:
            since = int((query.get("since") or ["0"])[0] or 0)
            if since:
                core.wait(since, LONG_POLL_SECONDS)
            return core.snapshot()

        def post_stage(handler: "Handler", query: Any) -> Any:
            file_paths = body_json(handler).get("paths") or []
            if not isinstance(file_paths, list):
                raise UserError("No files were given.")
            core.stage_files([str(p) for p in file_paths])
            return {"ok": True}

        def post_upload(handler: "Handler", query: Dict[str, List[str]]) -> Any:
            # Used when the interface runs in a web browser, which cannot tell
            # the app where a chosen file lives: the browser sends a copy.
            raw_name = (query.get("name") or ["upload"])[0]
            name = (
                re.sub(r"[^\w.\- ()\[\]]", "_", Path(raw_name).name, flags=re.UNICODE) or "upload"
            )
            length = int(handler.headers.get("Content-Length") or 0)
            if length <= 0:
                raise UserError("The file is empty.")
            folder = paths.uploads_dir() / uuid.uuid4().hex[:12]
            folder.mkdir(parents=True)
            target = folder / name
            try:
                with open(target, "wb") as out:
                    remaining = length
                    while remaining > 0:
                        chunk = handler.rfile.read(min(1 << 20, remaining))
                        if not chunk:
                            raise UserError("The upload was interrupted.")
                        out.write(chunk)
                        remaining -= len(chunk)
            except BaseException:
                shutil.rmtree(folder, ignore_errors=True)
                raise
            core.stage_files([str(target)], uploaded=True)
            return {"ok": True}

        def post_pick(handler: "Handler", query: Any) -> Any:
            if core.dialogs is None:
                raise UserError("The file chooser is not available here.")
            chosen = core.dialogs.open_files()
            if chosen:
                core.stage_files(chosen)
            return {"count": len(chosen)}

        def delete_staged(handler: "Handler", query: Any, staged_id: Optional[str] = None) -> Any:
            core.unstage(staged_id)
            return {"ok": True}

        def post_start(handler: "Handler", query: Any) -> Any:
            return {"started": core.start(body_json(handler))}

        def job_action(action: Callable[[str], None]) -> Callable[..., Any]:
            def run(handler: "Handler", query: Any, job_id: str) -> Any:
                action(job_id)
                return {"ok": True}

            return run

        def get_result(handler: "Handler", query: Any, job_id: str) -> Any:
            return core.result(job_id)

        def get_audio(handler: "Handler", query: Any, job_id: str) -> Any:
            file = core.audio_file(job_id)
            if file is None:
                handler.send_error(HTTPStatus.NOT_FOUND)
                return None
            handler.send_file(file, "audio/mp4", ranges=True)
            return None

        def post_rename(handler: "Handler", query: Any, job_id: str) -> Any:
            data = body_json(handler)
            core.rename_speaker(job_id, str(data.get("old") or ""), str(data.get("new") or ""))
            return core.result(job_id)

        def get_export(handler: "Handler", query: Dict[str, List[str]], job_id: str) -> Any:
            return core.export_text(job_id, (query.get("format") or ["txt"])[0])

        def post_export(handler: "Handler", query: Any, job_id: str) -> Any:
            fmt = str(body_json(handler).get("format") or "txt")
            return {"path": core.export_to_file(job_id, fmt)}

        def post_export_all(handler: "Handler", query: Any) -> Any:
            return core.export_all(str(body_json(handler).get("format") or "srt"))

        def post_clear(handler: "Handler", query: Any) -> Any:
            core.clear_finished()
            return {"ok": True}

        def post_download(handler: "Handler", query: Any, model_id: str) -> Any:
            core.download_model(model_id, str(body_json(handler).get("token") or "") or None)
            return {"ok": True}

        def post_cancel_download(handler: "Handler", query: Any, model_id: str) -> Any:
            core.cancel_download(model_id)
            return {"ok": True}

        def delete_model(handler: "Handler", query: Any, model_id: str) -> Any:
            core.remove_model(model_id)
            return {"ok": True}

        def post_refresh_models(handler: "Handler", query: Any) -> Any:
            core.refresh_models()
            return {"ok": True}

        def post_settings(handler: "Handler", query: Any) -> Any:
            core.update_settings(body_json(handler))
            return {"ok": True}

        def post_choose_folder(handler: "Handler", query: Any) -> Any:
            if core.dialogs is None:
                raise UserError("The folder chooser is not available here.")
            return {"folder": core.dialogs.choose_folder()}

        def post_reveal(handler: "Handler", query: Any) -> Any:
            core.reveal(str(body_json(handler).get("path") or ""))
            return {"ok": True}

        def post_open_link(handler: "Handler", query: Any) -> Any:
            core.open_link(str(body_json(handler).get("url") or ""))
            return {"ok": True}

        def post_check_updates(handler: "Handler", query: Any) -> Any:
            core.check_for_updates()
            return {"ok": True}

        def simple_action(action: Callable[[], None]) -> Callable[..., Any]:
            def run(handler: "Handler", query: Any) -> Any:
                action()
                return {"ok": True}

            return run

        def get_notices(handler: "Handler", query: Any) -> Any:
            return {"text": core.notices()}

        ident = r"([A-Za-z0-9._-]+)"
        routes: List[Route] = [
            ("GET", re.compile(r"/api/state"), get_state),
            ("POST", re.compile(r"/api/staged"), post_stage),
            ("POST", re.compile(r"/api/staged/pick"), post_pick),
            ("POST", re.compile(r"/api/upload"), post_upload),
            ("DELETE", re.compile(r"/api/staged"), delete_staged),
            ("DELETE", re.compile(rf"/api/staged/{ident}"), delete_staged),
            ("POST", re.compile(r"/api/start"), post_start),
            ("POST", re.compile(rf"/api/jobs/{ident}/cancel"), job_action(core.cancel_job)),
            ("POST", re.compile(rf"/api/jobs/{ident}/retry"), job_action(core.retry_job)),
            ("DELETE", re.compile(rf"/api/jobs/{ident}"), job_action(core.remove_job)),
            ("GET", re.compile(rf"/api/jobs/{ident}/result"), get_result),
            ("GET", re.compile(rf"/api/jobs/{ident}/audio"), get_audio),
            ("POST", re.compile(rf"/api/jobs/{ident}/speaker"), post_rename),
            ("GET", re.compile(rf"/api/jobs/{ident}/export"), get_export),
            ("POST", re.compile(rf"/api/jobs/{ident}/export"), post_export),
            ("POST", re.compile(r"/api/export-all"), post_export_all),
            ("POST", re.compile(r"/api/jobs/clear"), post_clear),
            ("POST", re.compile(rf"/api/models/{ident}/download"), post_download),
            ("POST", re.compile(rf"/api/models/{ident}/cancel"), post_cancel_download),
            ("DELETE", re.compile(rf"/api/models/{ident}"), delete_model),
            ("POST", re.compile(r"/api/models/refresh"), post_refresh_models),
            ("POST", re.compile(r"/api/settings"), post_settings),
            ("POST", re.compile(r"/api/choose-folder"), post_choose_folder),
            ("POST", re.compile(r"/api/reveal"), post_reveal),
            ("POST", re.compile(r"/api/open-link"), post_open_link),
            ("POST", re.compile(r"/api/updates/check"), post_check_updates),
            ("POST", re.compile(r"/api/nvidia/install"), simple_action(core.install_nvidia)),
            ("POST", re.compile(r"/api/nvidia/cancel"), simple_action(core.nvidia.cancel)),
            ("POST", re.compile(r"/api/nvidia/dismiss"), simple_action(core.dismiss_nvidia)),
            ("DELETE", re.compile(r"/api/nvidia"), simple_action(core.remove_nvidia)),
            ("POST", re.compile(r"/api/restart"), simple_action(core.restart)),
            ("GET", re.compile(r"/api/notices"), get_notices),
        ]

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"
            server_version = "SpeechApp"

            def log_message(self, format: str, *args: Any) -> None:
                logger.debug("%s %s", self.address_string(), format % args)

            # -- access control ---------------------------------------------------

            def _host_ok(self) -> bool:
                host = (self.headers.get("Host") or "").lower()
                return host in (f"127.0.0.1:{server.port}", f"localhost:{server.port}")

            def _has_session(self) -> bool:
                if not server.require_session:
                    return True
                cookie = SimpleCookie(self.headers.get("Cookie") or "")
                value = cookie[COOKIE].value if COOKIE in cookie else ""
                return secrets.compare_digest(value, server.key)

            # -- responses --------------------------------------------------------

            def send_json(self, data: Any, status: int = 200) -> None:
                body = json.dumps(data, ensure_ascii=False).encode("utf-8")
                self.send_response(status)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(body)

            def send_file(self, file: Path, content_type: str, ranges: bool = False) -> None:
                size = file.stat().st_size
                first, last, status = 0, size - 1, 200
                header = self.headers.get("Range") if ranges else None
                match = re.fullmatch(r"bytes=(\d*)-(\d*)", header.strip()) if header else None
                if match and (match.group(1) or match.group(2)):
                    if match.group(1):
                        first = int(match.group(1))
                        last = min(int(match.group(2)), size - 1) if match.group(2) else size - 1
                    else:  # "bytes=-N": the last N bytes
                        first = max(0, size - int(match.group(2)))
                    if first > last or first >= size:
                        self.send_response(HTTPStatus.REQUESTED_RANGE_NOT_SATISFIABLE)
                        self.send_header("Content-Range", f"bytes */{size}")
                        self.send_header("Content-Length", "0")
                        self.end_headers()
                        return
                    status = 206
                self.send_response(status)
                self.send_header("Content-Type", content_type)
                self.send_header("Content-Length", str(last - first + 1))
                self.send_header("Cache-Control", "no-store")
                if ranges:
                    self.send_header("Accept-Ranges", "bytes")
                if status == 206:
                    self.send_header("Content-Range", f"bytes {first}-{last}/{size}")
                self.end_headers()
                if self.command == "HEAD":
                    return
                with open(file, "rb") as source:
                    source.seek(first)
                    remaining = last - first + 1
                    while remaining > 0:
                        chunk = source.read(min(1 << 16, remaining))
                        if not chunk:
                            break
                        self.wfile.write(chunk)
                        remaining -= len(chunk)

            def _static(self, path: str) -> None:
                name = "index.html" if path in ("", "/") else path.lstrip("/")
                root = paths.web_dir().resolve()
                file = (root / name).resolve()
                if root not in file.parents or not file.is_file():
                    self.send_error(HTTPStatus.NOT_FOUND)
                    return
                content_type = mimetypes.guess_type(file.name)[0] or "application/octet-stream"
                if content_type.startswith("text/") or content_type.endswith(
                    ("javascript", "json")
                ):
                    content_type += "; charset=utf-8"
                self.send_file(file, content_type)

            # -- dispatch ---------------------------------------------------------

            def _handle(self) -> None:
                parts = urlsplit(self.path)
                query = parse_qs(parts.query)
                path = parts.path.rstrip("/") or "/"
                if not self._host_ok():
                    self.send_error(HTTPStatus.FORBIDDEN)
                    return

                # The window opens "/?k=<key>" once and receives the session cookie.
                if self.command == "GET" and path == "/" and "k" in query:
                    if secrets.compare_digest(query["k"][0], server.key):
                        self.send_response(HTTPStatus.FOUND)
                        self.send_header("Location", "/")
                        self.send_header(
                            "Set-Cookie",
                            f"{COOKIE}={server.key}; Path=/; HttpOnly; SameSite=Strict",
                        )
                        self.send_header("Content-Length", "0")
                        self.end_headers()
                    else:
                        self.send_error(HTTPStatus.FORBIDDEN)
                    return
                if not self._has_session():
                    self.send_error(HTTPStatus.FORBIDDEN)
                    return

                if not path.startswith("/api/"):
                    if self.command in ("GET", "HEAD"):
                        self._static(path)
                    else:
                        self.send_error(HTTPStatus.METHOD_NOT_ALLOWED)
                    return

                for method, pattern, function in routes:
                    match = pattern.fullmatch(path)
                    if method != self.command or match is None:
                        continue
                    try:
                        answer = function(self, query, *match.groups())
                    except UserError as exc:
                        self.send_json({"error": str(exc)}, 400)
                    except (BrokenPipeError, ConnectionResetError):
                        raise
                    except Exception as exc:
                        logger.exception("Request failed: %s %s", self.command, path)
                        self.send_json({"error": f"Something went wrong: {exc}"}, 500)
                    else:
                        if answer is not None:
                            self.send_json(answer)
                    return
                self.send_error(HTTPStatus.NOT_FOUND)

            def _safely(self) -> None:
                try:
                    self._handle()
                except (BrokenPipeError, ConnectionResetError):
                    self.close_connection = True  # the window went away mid-answer

            do_GET = do_HEAD = do_POST = do_DELETE = _safely

        return Handler
