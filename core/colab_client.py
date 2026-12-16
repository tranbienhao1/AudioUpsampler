"""Streaming HTTP client to offload audio upsampling to a remote Google Colab GPU server."""

from __future__ import annotations

import base64
import hashlib
import http.client
import json
import os
from pathlib import Path
import ssl
import sys
import threading
import time
from typing import Any, Callable
import urllib.error
import urllib.parse
import urllib.request

_CORE_DIR = str(Path(__file__).resolve().parent)
_ROOT_DIR = str(Path(__file__).resolve().parent.parent)
for _p in (_ROOT_DIR, _CORE_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import pipeline

COLAB_NOTEBOOK_URL = (
    "https://colab.research.google.com/github/tranbienhao1/AudioUpsampler/blob/main/"
    "colab/AudioUpsampler_GPU_Server.ipynb"
)
_CHUNK_BYTES = 262144  # 256 KB streaming chunk size


def parse_connection_string(raw_url: str, token: str = "") -> tuple[str, str]:
    """Parse either (url, token) or combined 'https://xxx.trycloudflare.com|TOKEN' string."""
    s = (raw_url or "").strip()
    tok = (token or "").strip()
    if "|" in s:
        u_part, t_part = s.split("|", 1)
        s = u_part.strip()
        if t_part.strip():
            tok = t_part.strip()
    s = s.rstrip("/")
    if not s:
        return "", tok
    parsed = urllib.parse.urlparse(s)
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        raise ValueError(f"URL Colab không hợp lệ: {s}")
    return s, tok


def find_default_sync_file() -> Path | None:
    """Locate Google Drive Desktop server_url.json if mounted on the user's PC."""
    candidates: list[Path] = []
    if os.name == "nt":
        for drive in ("G:", "H:", "D:", "E:", "F:"):
            candidates.append(Path(f"{drive}/My Drive/AudioUpsampler_Server/server_url.json"))
            candidates.append(Path(f"{drive}/Drive của tôi/AudioUpsampler_Server/server_url.json"))
    home = Path.home()
    candidates.extend([
        home / "Google Drive" / "My Drive" / "AudioUpsampler_Server" / "server_url.json",
        home / "My Drive" / "AudioUpsampler_Server" / "server_url.json",
    ])
    for cand in candidates:
        try:
            if cand.is_file():
                return cand
        except OSError:
            continue
    return None


def load_sync_file(sync_path: Path | str) -> tuple[str, str]:
    """Read URL and Bearer token from a Google Drive sync JSON file."""
    p = Path(sync_path).expanduser()
    if not p.is_file():
        raise FileNotFoundError(f"Không tìm thấy tệp đồng bộ Colab: {p}")
    data = json.loads(p.read_text(encoding="utf-8"))
    url, tok = parse_connection_string(str(data.get("url") or ""), str(data.get("token") or ""))
    if not url:
        raise ValueError(f"Tệp {p.name} chưa có URL hợp lệ.")
    return url, tok


def resolve_colab_endpoint(url: str = "", token: str = "", sync_file: str = "") -> tuple[str, str]:
    """Resolve active Colab server (url, token) from explicit inputs or Drive sync file."""
    u_clean, t_clean = parse_connection_string(url, token)
    sf = (sync_file or "").strip()
    if not u_clean and sf:
        return load_sync_file(sf)
    if not u_clean and not sf:
        auto_sf = find_default_sync_file()
        if auto_sf is not None:
            return load_sync_file(auto_sf)
    return u_clean, t_clean


def _open_conn(base_url: str, timeout: float = 30.0) -> tuple[http.client.HTTPConnection, str]:
    parsed = urllib.parse.urlparse(base_url)
    host = parsed.hostname or ""
    if parsed.scheme == "https":
        port = parsed.port or 443
        ctx = ssl.create_default_context()
        conn: http.client.HTTPConnection = http.client.HTTPSConnection(host, port, timeout=timeout, context=ctx)
    else:
        port = parsed.port or 80
        conn = http.client.HTTPConnection(host, port, timeout=timeout)
    prefix = parsed.path.rstrip("/")
    return conn, prefix


def _auth_headers(token: str) -> dict[str, str]:
    hdrs: dict[str, str] = {"User-Agent": "AudioUpsampler-ColabClient/1.8"}
    if token:
        hdrs["Authorization"] = f"Bearer {token}"
    return hdrs


def _http_json(
    base_url: str,
    method: str,
    path: str,
    token: str = "",
    payload: dict[str, Any] | None = None,
    timeout: float = 15.0,
) -> dict[str, Any]:
    url = base_url.rstrip("/") + path
    body = json.dumps(payload, ensure_ascii=False).encode("utf-8") if payload is not None else None
    hdrs = _auth_headers(token)
    if body is not None:
        hdrs["Content-Type"] = "application/json; charset=utf-8"
    req = urllib.request.Request(url, data=body, headers=hdrs, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
            return json.loads(raw) if raw else {}
    except urllib.error.HTTPError as exc:
        try:
            err_body = exc.read().decode("utf-8", errors="replace")
        finally:
            exc.close()
        if exc.code == 401:
            raise RuntimeError("Colab Server từ chối kết nối (401): sai Token xác thực.") from exc
        raise RuntimeError(f"Colab Server lỗi HTTP {exc.code}: {err_body or exc.reason}") from exc
    except urllib.error.URLError as exc:
        raise RuntimeError(f"Không kết nối được tới Colab Server ({base_url}): {exc.reason}") from exc


def check_health(base_url: str, token: str = "", timeout: float = 10.0) -> dict[str, Any]:
    """Query Colab GPU server health, GPU model, and runtime readiness."""
    u, t = parse_connection_string(base_url, token)
    if not u:
        raise ValueError("Chưa nhập URL Colab GPU Server.")
    return _http_json(u, "GET", "/health", token=t, timeout=timeout)


def _stream_upload_file(
    base_url: str,
    path: str,
    file_path: Path,
    token: str,
    extra_headers: dict[str, str],
    progress_cb: Callable[[float, str], None] | None = None,
    prog_start: float = 0.0,
    prog_span: float = 12.0,
    prog_label: str = "Upload Colab",
    cancel_event: threading.Event | None = None,
) -> dict[str, Any]:
    total_bytes = file_path.stat().st_size
    conn, prefix = _open_conn(base_url, timeout=120.0)
    try:
        conn.putrequest("POST", prefix + path)
        for k, v in _auth_headers(token).items():
            conn.putheader(k, v)
        for k, v in extra_headers.items():
            conn.putheader(k, v)
        conn.putheader("Content-Type", "application/octet-stream")
        conn.putheader("Content-Length", str(total_bytes))
        conn.putheader("Connection", "close")
        conn.endheaders()

        sent = 0
        with file_path.open("rb") as fh:
            while True:
                if cancel_event and cancel_event.is_set():
                    raise InterruptedError("Đã hủy")
                blk = fh.read(_CHUNK_BYTES)
                if not blk:
                    break
                conn.send(blk)
                sent += len(blk)
                if progress_cb and total_bytes > 0:
                    pct = prog_start + (sent / float(total_bytes)) * prog_span
                    progress_cb(min(prog_start + prog_span, pct), prog_label)

        resp = conn.getresponse()
        raw = resp.read().decode("utf-8", errors="replace")
        if resp.status == 401:
            raise RuntimeError("Colab Server từ chối kết nối (401): sai Token xác thực.")
        if resp.status >= 400:
            raise RuntimeError(f"Upload lên Colab lỗi HTTP {resp.status}: {raw}")
        return json.loads(raw) if raw else {}
    finally:
        conn.close()


def _stream_download_file(
    base_url: str,
    path: str,
    dest_path: Path,
    token: str,
    progress_cb: Callable[[float, str], None] | None = None,
    cancel_event: threading.Event | None = None,
) -> None:
    conn, prefix = _open_conn(base_url, timeout=180.0)
    part_path = dest_path.with_name(dest_path.name + ".part")
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        conn.putrequest("GET", prefix + path)
        for k, v in _auth_headers(token).items():
            conn.putheader(k, v)
        conn.putheader("Connection", "close")
        conn.endheaders()

        resp = conn.getresponse()
        if resp.status >= 400:
            raw = resp.read().decode("utf-8", errors="replace")
            raise RuntimeError(f"Tải kết quả từ Colab lỗi HTTP {resp.status}: {raw}")

        total_bytes = int(resp.getheader("Content-Length") or "0")
        expected_sha = (resp.getheader("X-Output-SHA256") or "").strip().lower()
        h = hashlib.sha256()
        recvd = 0
        with part_path.open("wb") as fh:
            while True:
                if cancel_event and cancel_event.is_set():
                    raise InterruptedError("Đã hủy")
                blk = resp.read(_CHUNK_BYTES)
                if not blk:
                    break
                fh.write(blk)
                h.update(blk)
                recvd += len(blk)
                if progress_cb and total_bytes > 0:
                    pct = 90.0 + (recvd / float(total_bytes)) * 10.0
                    progress_cb(min(99.9, pct), "Tải về máy")

        if expected_sha and h.hexdigest().lower() != expected_sha:
            raise RuntimeError("Lỗi kiểm tra toàn vẹn SHA-256 khi tải file từ Colab.")
        os.replace(part_path, dest_path)
    except Exception:
        part_path.unlink(missing_ok=True)
        raise
    finally:
        conn.close()


def offload_upsample(
    source: Path,
    output_dir: Path | None,
    base_url: str,
    token: str = "",
    *,
    sample_rate: int | None = 48000,
    overwrite: bool = False,
    clean: str = "auto",
    normalize: bool = False,
    info_out: list[str] | None = None,
    output_format: str = "flac16",
    cancel_event: threading.Event | None = None,
    progress_cb: Callable[[float, str], None] | None = None,
    skip_existing: bool = False,
    ai_shifts: int = 1,
    reference: Path | None = None,
    package_rar: bool = False,
    target_lufs: float = -14.0,
    trim_silence: bool = False,
    run_qa: bool = False,
    auto_fade: bool = False,
    fix_tags: bool = False,
    auto_stereo_fix: bool = False,
    auto_mood_tag: bool = False,
    podcast_polish: bool = False,
    auto_dehum: bool = False,
    auto_declip: bool = False,
    auto_monobass: bool = False,
    analog_warmth: str = "",
    ultra_smooth: bool = False,
    auto_bpm_key: bool = False,
    poll_interval: float = 0.5,
) -> Path | None:
    """Upload audio to Colab GPU Server, process remotely, and stream verified result back."""
    if cancel_event and cancel_event.is_set():
        raise InterruptedError("Đã hủy")

    src = Path(source).expanduser().resolve()
    if not src.is_file():
        raise FileNotFoundError(src)

    base_u, tok = parse_connection_string(base_url, token)
    if not base_u:
        raise ValueError("Chưa cấu hình URL Colab GPU Server.")

    out_cfg = pipeline.OUTPUT_FORMATS[output_format]
    target_dir = output_dir.expanduser().resolve() if output_dir else src.parent
    target_dir.mkdir(parents=True, exist_ok=True)
    expected_ext = ".rar" if package_rar else str(out_cfg["ext"])
    expected_dest = target_dir / f"{src.stem}{expected_ext}"

    if expected_dest.exists() and not overwrite:
        if skip_existing:
            return None
        raise FileExistsError(f"Đã tồn tại: {expected_dest} (bật Ghi đè để thay thế)")

    has_ref = reference is not None and Path(reference).is_file()
    opts = {
        "filename": src.name,
        "sample_rate": sample_rate,
        "clean": clean,
        "normalize": bool(normalize),
        "output_format": output_format,
        "smart_retry": True,
        "ai_shifts": int(ai_shifts),
        "package_rar": bool(package_rar),
        "target_lufs": float(target_lufs),
        "trim_silence": bool(trim_silence),
        "run_qa": bool(run_qa),
        "auto_fade": bool(auto_fade),
        "fix_tags": bool(fix_tags),
        "auto_stereo_fix": bool(auto_stereo_fix),
        "auto_mood_tag": bool(auto_mood_tag),
        "podcast_polish": bool(podcast_polish),
        "auto_dehum": bool(auto_dehum),
        "auto_declip": bool(auto_declip),
        "auto_monobass": bool(auto_monobass),
        "analog_warmth": str(analog_warmth or ""),
        "ultra_smooth": bool(ultra_smooth),
        "auto_bpm_key": bool(auto_bpm_key),
        "has_reference": has_ref,
    }
    b64_opts = base64.b64encode(json.dumps(opts, ensure_ascii=False).encode("utf-8")).decode("ascii")

    job = _stream_upload_file(
        base_u,
        "/jobs",
        src,
        tok,
        {"X-Job-Options-B64": b64_opts},
        progress_cb=progress_cb,
        prog_start=0.0,
        prog_span=10.0 if has_ref else 12.0,
        prog_label="Upload Colab",
        cancel_event=cancel_event,
    )
    job_id = str(job["job_id"])

    if has_ref and reference is not None:
        ref_p = Path(reference).expanduser().resolve()
        _stream_upload_file(
            base_u,
            f"/jobs/{job_id}/reference",
            ref_p,
            tok,
            {"X-Ref-Filename": urllib.parse.quote(ref_p.name)},
            progress_cb=progress_cb,
            prog_start=10.0,
            prog_span=2.0,
            prog_label="Upload bài mẫu",
            cancel_event=cancel_event,
        )

    final_snap: dict[str, Any] = job
    while True:
        if cancel_event and cancel_event.is_set():
            try:
                _http_json(base_u, "POST", f"/jobs/{job_id}/cancel", token=tok, timeout=5.0)
            except Exception:
                pass
            raise InterruptedError("Đã hủy")

        snap = _http_json(base_u, "GET", f"/jobs/{job_id}", token=tok, timeout=20.0)
        status = str(snap.get("status") or "")
        if status == "done":
            final_snap = snap
            break
        if status == "cancelled":
            raise InterruptedError("Đã hủy trên Colab Server")
        if status == "error":
            raise RuntimeError(f"Colab GPU xử lý lỗi: {snap.get('error') or 'Không rõ lỗi'}")

        if progress_cb:
            remote_pct = float(snap.get("progress") or 0.0)
            sp = str(snap.get("speed") or "").strip()
            lbl = f"Colab GPU {sp}".strip()
            progress_cb(min(89.9, 12.0 + remote_pct * 0.78), lbl)
        time.sleep(max(0.05, float(poll_interval)))

    remote_name = str(final_snap.get("output_name") or expected_dest.name)
    final_dest = target_dir / remote_name
    _stream_download_file(
        base_u,
        f"/jobs/{job_id}/download",
        final_dest,
        tok,
        progress_cb=progress_cb,
        cancel_event=cancel_event,
    )
    if progress_cb:
        progress_cb(100.0, "Colab GPU")

    if info_out is not None:
        srv_notes = final_snap.get("notes") or []
        note_str = ", ".join(str(n) for n in srv_notes if n)
        info_out.append(f"ColabGPU, {note_str}" if note_str else "ColabGPU")
    return final_dest


def request_shutdown(
    base_url: str,
    token: str = "",
    *,
    delay_sec: float = 1.5,
    reason: str = "batch_complete",
    timeout: float = 8.0,
) -> bool:
    """Tell the Colab GPU server to shut down and unassign the Colab VM immediately."""
    u, t = parse_connection_string(base_url, token)
    if not u:
        return False
    try:
        res = _http_json(
            u,
            "POST",
            "/shutdown",
            token=t,
            payload={"delay_sec": float(delay_sec), "reason": str(reason)},
            timeout=timeout,
        )
        return bool(res.get("ok") or res.get("shutting_down"))
    except Exception:
        return False
