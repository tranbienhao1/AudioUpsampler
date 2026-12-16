"""Remote Colab GPU HTTP inference server with streaming I/O and idle/batch auto-shutdown."""

from __future__ import annotations

import argparse
import base64
import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import hmac
import json
import os
from pathlib import Path
import secrets
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from typing import Any, Callable
import urllib.parse
import uuid

_CORE_DIR = str(Path(__file__).resolve().parent)
_ROOT_DIR = str(Path(__file__).resolve().parent.parent)
for _p in (_ROOT_DIR, _CORE_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import ai_ort
import pipeline

_CHUNK_BYTES = 262144  # 256 KB streaming chunk size


def _safe_filename(name: str, fallback: str = "audio.bin") -> str:
    cleaned = Path(name or fallback).name.strip().replace("\x00", "")
    return cleaned or fallback


def _detect_gpu_name() -> str:
    try:
        res = subprocess.run(
            ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            timeout=4,
        )
        if res.returncode == 0 and res.stdout.strip():
            return res.stdout.strip().splitlines()[0].strip()
    except Exception:
        pass
    return ai_ort.describe_accel(ai_ort.get_ort_providers())


def _default_colab_unassign() -> None:
    """Terminate the Google Colab runtime cleanly when running inside Colab."""
    try:
        from google.colab import runtime  # type: ignore[import-not-found]

        runtime.unassign()
    except Exception:
        pass


class ColabJobManager:
    """Manage queued/running audio upsample jobs on the remote GPU server."""

    def __init__(self, max_concurrent: int = 1) -> None:
        self._lock = threading.Lock()
        self._sem = threading.Semaphore(max(1, int(max_concurrent)))
        self._jobs: dict[str, dict[str, Any]] = {}
        self.last_activity = time.monotonic()

    def touch(self) -> None:
        with self._lock:
            self.last_activity = time.monotonic()

    def active_count(self) -> int:
        with self._lock:
            return sum(
                1
                for j in self._jobs.values()
                if j["status"] in ("awaiting_reference", "queued", "running")
            )

    def create_job(
        self,
        input_path: Path,
        work_dir: Path,
        options: dict[str, Any],
    ) -> dict[str, Any]:
        job_id = uuid.uuid4().hex[:16]
        has_ref = bool(options.get("has_reference"))
        job: dict[str, Any] = {
            "job_id": job_id,
            "status": "awaiting_reference" if has_ref else "queued",
            "progress": 0.0,
            "speed": "",
            "stage": "Đang chờ" if has_ref else "Trong hàng đợi GPU",
            "notes": [],
            "input_path": input_path,
            "ref_path": None,
            "work_dir": work_dir,
            "output_path": None,
            "output_name": "",
            "size_bytes": 0,
            "sha256": "",
            "error": "",
            "options": dict(options),
            "cancel_event": threading.Event(),
            "proc_registry": [],
            "proc_lock": threading.Lock(),
            "downloaded": False,
        }
        with self._lock:
            self._jobs[job_id] = job
            self.last_activity = time.monotonic()
        if not has_ref:
            self._spawn_worker(job_id)
        return self.snapshot(job_id)  # type: ignore[return-value]

    def attach_reference_and_start(self, job_id: str, ref_path: Path) -> dict[str, Any] | None:
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None:
                return None
            job["ref_path"] = ref_path
            if job["status"] == "awaiting_reference":
                job["status"] = "queued"
                job["stage"] = "Trong hàng đợi GPU"
            self.last_activity = time.monotonic()
        self._spawn_worker(job_id)
        return self.snapshot(job_id)

    def _spawn_worker(self, job_id: str) -> None:
        t = threading.Thread(target=self._run_job, args=(job_id,), daemon=True)
        t.start()

    def _run_job(self, job_id: str) -> None:
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None:
                return
            cancel_ev: threading.Event = job["cancel_event"]
            proc_reg: list[Any] = job["proc_registry"]
            proc_lock: threading.Lock = job["proc_lock"]
            src: Path = job["input_path"]
            ref_path: Path | None = job["ref_path"]
            work_dir: Path = job["work_dir"]
            opts: dict[str, Any] = dict(job["options"])

        out_dir = work_dir / "output"
        out_dir.mkdir(parents=True, exist_ok=True)

        with self._sem:
            if cancel_ev.is_set():
                with self._lock:
                    job["status"] = "cancelled"
                    job["stage"] = "Đã hủy"
                return
            with self._lock:
                job["status"] = "running"
                job["stage"] = "Đang xử lý trên Colab GPU"
                self.last_activity = time.monotonic()

            def _on_prog(pct: float, sp: str) -> None:
                with self._lock:
                    j = self._jobs.get(job_id)
                    if j is not None:
                        j["progress"] = float(pct)
                        j["speed"] = str(sp or "")
                        self.last_activity = time.monotonic()

            notes: list[str] = []
            try:
                sr_val = opts.get("sample_rate", 48000)
                dest = pipeline.upsample_with_smart_retry(
                    src,
                    out_dir,
                    None if sr_val is None else int(sr_val),
                    True,
                    str(opts.get("clean", "auto")),
                    bool(opts.get("normalize", False)),
                    notes,
                    str(opts.get("output_format", "flac16")),
                    smart_retry=bool(opts.get("smart_retry", True)),
                    cancel_event=cancel_ev,
                    proc_registry=proc_reg,
                    proc_lock=proc_lock,
                    progress_cb=_on_prog,
                    skip_existing=False,
                    ai_shifts=int(opts.get("ai_shifts", 1)),
                    reference=ref_path,
                    package_rar=bool(opts.get("package_rar", False)),
                    target_lufs=float(opts.get("target_lufs", -14.0)),
                    trim_silence=bool(opts.get("trim_silence", False)),
                    run_qa=bool(opts.get("run_qa", False)),
                    auto_fade=bool(opts.get("auto_fade", False)),
                    fix_tags=bool(opts.get("fix_tags", False)),
                    auto_stereo_fix=bool(opts.get("auto_stereo_fix", False)),
                    auto_mood_tag=bool(opts.get("auto_mood_tag", False)),
                    podcast_polish=bool(opts.get("podcast_polish", False)),
                    auto_dehum=bool(opts.get("auto_dehum", False)),
                    auto_declip=bool(opts.get("auto_declip", False)),
                    auto_monobass=bool(opts.get("auto_monobass", False)),
                    analog_warmth=str(opts.get("analog_warmth", "")),
                    ultra_smooth=bool(opts.get("ultra_smooth", False)),
                    auto_bpm_key=bool(opts.get("auto_bpm_key", False)),
                )
                if dest is None or not dest.is_file():
                    raise RuntimeError("Server không tạo được tệp đầu ra.")
                h = hashlib.sha256()
                with dest.open("rb") as fh:
                    while True:
                        blk = fh.read(_CHUNK_BYTES)
                        if not blk:
                            break
                        h.update(blk)
                with self._lock:
                    job["output_path"] = dest
                    job["output_name"] = dest.name
                    job["size_bytes"] = dest.stat().st_size
                    job["sha256"] = h.hexdigest()
                    job["notes"] = notes
                    job["progress"] = 100.0
                    job["status"] = "done"
                    job["stage"] = "Hoàn tất"
                    self.last_activity = time.monotonic()
            except InterruptedError:
                with self._lock:
                    job["status"] = "cancelled"
                    job["stage"] = "Đã hủy"
                    self.last_activity = time.monotonic()
                shutil.rmtree(work_dir, ignore_errors=True)
            except Exception as exc:
                with self._lock:
                    job["status"] = "error"
                    job["error"] = str(exc)
                    job["stage"] = "Lỗi"
                    self.last_activity = time.monotonic()
                shutil.rmtree(work_dir, ignore_errors=True)

    def snapshot(self, job_id: str) -> dict[str, Any] | None:
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None:
                return None
            return {
                "job_id": job["job_id"],
                "status": job["status"],
                "progress": round(float(job["progress"]), 2),
                "speed": job["speed"],
                "stage": job["stage"],
                "notes": list(job["notes"]),
                "output_name": job["output_name"],
                "size_bytes": int(job["size_bytes"]),
                "sha256": job["sha256"],
                "error": job["error"],
            }

    def get_download_info(self, job_id: str) -> tuple[Path, str, str, int, Path] | None:
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None or job["status"] != "done" or job["output_path"] is None:
                return None
            return (
                job["output_path"],
                job["output_name"],
                job["sha256"],
                int(job["size_bytes"]),
                job["work_dir"],
            )

    def mark_downloaded_and_cleanup(self, job_id: str) -> None:
        work_dir: Path | None = None
        with self._lock:
            job = self._jobs.get(job_id)
            if job is not None:
                job["downloaded"] = True
                work_dir = job["work_dir"]
        if work_dir is not None:
            shutil.rmtree(work_dir, ignore_errors=True)

    def cancel_job(self, job_id: str) -> bool:
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None:
                return False
            job["cancel_event"].set()
            proc_lock: threading.Lock = job["proc_lock"]
            proc_reg: list[Any] = job["proc_registry"]
        with proc_lock:
            for p in list(proc_reg):
                pipeline._kill_process_tree(p)
        return True

    def cleanup_all(self) -> None:
        with self._lock:
            dirs = [j["work_dir"] for j in self._jobs.values()]
        for d in dirs:
            shutil.rmtree(d, ignore_errors=True)


class ColabUpsampleServer(ThreadingHTTPServer):
    """ThreadingHTTPServer hosting ColabJobManager and graceful shutdown coordination."""

    daemon_threads = True
    allow_reuse_address = True

    def __init__(
        self,
        server_address: tuple[str, int],
        RequestHandlerClass: type[BaseHTTPRequestHandler],
        *,
        token: str = "",
        idle_timeout_sec: float = 600.0,
        max_concurrent: int = 1,
        shutdown_callback: Callable[[], None] | None = None,
    ) -> None:
        self.auth_token = token
        self.idle_timeout_sec = float(idle_timeout_sec)
        self.manager = ColabJobManager(max_concurrent=max_concurrent)
        self.gpu_name = _detect_gpu_name()
        self.accel_label = ai_ort.describe_accel(ai_ort.get_ort_providers())
        self.shutdown_callback = shutdown_callback if shutdown_callback is not None else _default_colab_unassign
        self._shutdown_lock = threading.Lock()
        self._shutting_down = False
        self._active_downloads = 0
        self._watchdog_stop = threading.Event()
        super().__init__(server_address, RequestHandlerClass)
        if self.idle_timeout_sec > 0:
            self._watchdog_thread = threading.Thread(target=self._idle_watchdog, daemon=True)
            self._watchdog_thread.start()

    def _idle_watchdog(self) -> None:
        interval = min(5.0, max(0.05, self.idle_timeout_sec / 4.0))
        while not self._watchdog_stop.wait(interval):
            if self._shutting_down:
                return
            if self.manager.active_count() > 0 or self._active_downloads > 0:
                continue
            idle_for = time.monotonic() - self.manager.last_activity
            if idle_for >= self.idle_timeout_sec:
                self.trigger_shutdown(delay_sec=0.05, reason="idle_timeout")
                return

    def trigger_shutdown(self, delay_sec: float = 1.0, reason: str = "requested") -> None:
        with self._shutdown_lock:
            if self._shutting_down:
                return
            self._shutting_down = True
        self._watchdog_stop.set()

        def _do_shutdown() -> None:
            time.sleep(max(0.0, float(delay_sec)))
            deadline = time.monotonic() + 30.0
            while self._active_downloads > 0 and time.monotonic() < deadline:
                time.sleep(0.1)
            try:
                self.shutdown()
            except Exception:
                pass
            try:
                self.server_close()
            except Exception:
                pass
            self.manager.cleanup_all()
            if callable(self.shutdown_callback):
                try:
                    self.shutdown_callback()
                except Exception:
                    pass

        threading.Thread(target=_do_shutdown, daemon=True).start()


class _ColabRequestHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        return

    @property
    def srv(self) -> ColabUpsampleServer:
        return self.server  # type: ignore[return-value]

    def _send_json(self, code: int, payload: dict[str, Any]) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Connection", "close")
        self.end_headers()
        self.wfile.write(body)

    def _authorized(self) -> bool:
        expected = self.srv.auth_token
        if not expected:
            return True
        auth = self.headers.get("Authorization", "")
        if auth.startswith("Bearer "):
            provided = auth[7:].strip()
            if hmac.compare_digest(provided, expected):
                return True
        self._send_json(401, {"ok": False, "error": "Unauthorized"})
        return False

    def _stream_body_to_file(self, dest: Path) -> int:
        length = int(self.headers.get("Content-Length", "0") or "0")
        if length <= 0:
            raise ValueError("Thiếu nội dung tệp tải lên (Content-Length <= 0).")
        dest.parent.mkdir(parents=True, exist_ok=True)
        remaining = length
        written = 0
        with dest.open("wb") as fh:
            while remaining > 0:
                chunk = self.rfile.read(min(_CHUNK_BYTES, remaining))
                if not chunk:
                    raise EOFError("Kết nối upload bị ngắt giữa chừng.")
                fh.write(chunk)
                remaining -= len(chunk)
                written += len(chunk)
        return written

    def do_GET(self) -> None:
        if not self._authorized():
            return
        parsed = urllib.parse.urlparse(self.path)
        parts = [p for p in parsed.path.split("/") if p]
        self.srv.manager.touch()

        if parts == ["health"]:
            idle_rem = (
                max(0.0, self.srv.idle_timeout_sec - (time.monotonic() - self.srv.manager.last_activity))
                if self.srv.idle_timeout_sec > 0
                else -1.0
            )
            self._send_json(
                200,
                {
                    "ok": True,
                    "gpu": self.srv.gpu_name,
                    "accel": self.srv.accel_label,
                    "models_ready": pipeline.get_ai_runtime_summary(),
                    "active_jobs": self.srv.manager.active_count(),
                    "idle_timeout_sec": self.srv.idle_timeout_sec,
                    "idle_remaining_sec": round(idle_rem, 1),
                    "version": "1.8.0",
                },
            )
            return

        if len(parts) == 2 and parts[0] == "jobs":
            snap = self.srv.manager.snapshot(parts[1])
            if snap is None:
                self._send_json(404, {"ok": False, "error": "Job not found"})
                return
            self._send_json(200, snap)
            return

        if len(parts) == 3 and parts[0] == "jobs" and parts[2] == "download":
            dl_info = self.srv.manager.get_download_info(parts[1])
            if dl_info is None:
                self._send_json(404, {"ok": False, "error": "Output not ready"})
                return
            out_path, out_name, sha256_hex, size_bytes, _work_dir = dl_info
            self.srv._active_downloads += 1
            try:
                self.send_response(200)
                self.send_header("Content-Type", "application/octet-stream")
                self.send_header("Content-Length", str(size_bytes))
                self.send_header("X-Output-Filename", urllib.parse.quote(out_name))
                self.send_header("X-Output-SHA256", sha256_hex)
                self.send_header("Connection", "close")
                self.end_headers()
                with out_path.open("rb") as fh:
                    while True:
                        blk = fh.read(_CHUNK_BYTES)
                        if not blk:
                            break
                        self.wfile.write(blk)
                self.wfile.flush()
                self.srv.manager.mark_downloaded_and_cleanup(parts[1])
            finally:
                self.srv._active_downloads = max(0, self.srv._active_downloads - 1)
            return

        self._send_json(404, {"ok": False, "error": "Not found"})

    def do_POST(self) -> None:
        if not self._authorized():
            return
        parsed = urllib.parse.urlparse(self.path)
        parts = [p for p in parsed.path.split("/") if p]
        self.srv.manager.touch()

        if parts == ["jobs"]:
            b64 = self.headers.get("X-Job-Options-B64", "")
            opts: dict[str, Any] = {}
            if b64:
                try:
                    opts = json.loads(base64.b64decode(b64.encode("ascii")).decode("utf-8"))
                except Exception as exc:
                    self._send_json(400, {"ok": False, "error": f"Invalid X-Job-Options-B64: {exc}"})
                    return
            fname = _safe_filename(str(opts.get("filename") or "input.wav"), "input.wav")
            work_dir = Path(tempfile.mkdtemp(prefix="colab_job_"))
            in_path = work_dir / "input" / fname
            try:
                self._stream_body_to_file(in_path)
            except Exception as exc:
                shutil.rmtree(work_dir, ignore_errors=True)
                self._send_json(400, {"ok": False, "error": str(exc)})
                return
            snap = self.srv.manager.create_job(in_path, work_dir, opts)
            self._send_json(202, snap)
            return

        if len(parts) == 3 and parts[0] == "jobs" and parts[2] == "reference":
            job_id = parts[1]
            snap_cur = self.srv.manager.snapshot(job_id)
            if snap_cur is None:
                self._send_json(404, {"ok": False, "error": "Job not found"})
                return
            raw_name = urllib.parse.unquote(self.headers.get("X-Ref-Filename", "reference.wav"))
            ref_name = _safe_filename(raw_name, "reference.wav")
            with self.srv.manager._lock:
                work_dir = self.srv.manager._jobs[job_id]["work_dir"]
            ref_path = work_dir / "ref" / ref_name
            try:
                self._stream_body_to_file(ref_path)
            except Exception as exc:
                self._send_json(400, {"ok": False, "error": str(exc)})
                return
            updated = self.srv.manager.attach_reference_and_start(job_id, ref_path)
            self._send_json(202, updated or {"ok": True})
            return

        if len(parts) == 3 and parts[0] == "jobs" and parts[2] == "cancel":
            if not self.srv.manager.cancel_job(parts[1]):
                self._send_json(404, {"ok": False, "error": "Job not found"})
                return
            self._send_json(200, {"ok": True, "cancelled": True})
            return

        if parts == ["shutdown"]:
            length = int(self.headers.get("Content-Length", "0") or "0")
            body_raw = self.rfile.read(min(length, 65536)) if length > 0 else b""
            delay_sec = 1.0
            reason = "batch_complete"
            if body_raw:
                try:
                    data = json.loads(body_raw.decode("utf-8"))
                    delay_sec = float(data.get("delay_sec", 1.0))
                    reason = str(data.get("reason", "batch_complete"))
                except Exception:
                    pass
            self._send_json(200, {"ok": True, "shutting_down": True, "reason": reason})
            self.srv.trigger_shutdown(delay_sec=delay_sec, reason=reason)
            return

        self._send_json(404, {"ok": False, "error": "Not found"})


def create_server(
    host: str = "0.0.0.0",
    port: int = 8765,
    *,
    token: str = "",
    idle_timeout_sec: float = 600.0,
    max_concurrent: int = 1,
    shutdown_callback: Callable[[], None] | None = None,
) -> ColabUpsampleServer:
    """Create a configured ColabUpsampleServer instance."""
    return ColabUpsampleServer(
        (host, int(port)),
        _ColabRequestHandler,
        token=token,
        idle_timeout_sec=idle_timeout_sec,
        max_concurrent=max_concurrent,
        shutdown_callback=shutdown_callback,
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="Colab GPU Audio Upsampler Server")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--token", default="")
    parser.add_argument("--idle-timeout", type=float, default=600.0)
    parser.add_argument("--max-concurrent", type=int, default=1)
    parser.add_argument("--sync-file", default="")
    parser.add_argument("--public-url", default="")
    args = parser.parse_args()

    token = args.token.strip() or secrets.token_urlsafe(24)
    srv = create_server(
        args.host,
        args.port,
        token=token,
        idle_timeout_sec=args.idle_timeout,
        max_concurrent=args.max_concurrent,
    )
    if args.sync_file:
        sync_p = Path(args.sync_file).expanduser()
        sync_p.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "url": (args.public_url or f"http://127.0.0.1:{srv.server_address[1]}").rstrip("/"),
            "token": token,
            "gpu": srv.gpu_name,
            "accel": srv.accel_label,
            "updated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        }
        sync_p.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    print(
        f"[ColabServer] Listening on {args.host}:{srv.server_address[1]} | "
        f"GPU: {srv.gpu_name} | Idle timeout: {args.idle_timeout:.0f}s",
        flush=True,
    )
    try:
        srv.serve_forever(poll_interval=0.5)
    except KeyboardInterrupt:
        srv.trigger_shutdown(delay_sec=0.0, reason="keyboard_interrupt")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
