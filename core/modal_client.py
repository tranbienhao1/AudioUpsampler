"""Pure-stdlib streaming HTTP client for Modal Serverless GPU offload (zero local AI imports)."""

from __future__ import annotations

import base64
import hashlib
import http.client
import json
import os
from pathlib import Path
import ssl
import subprocess
import sys
import threading
import time
from typing import Any, Callable
import urllib.error
import urllib.parse
import urllib.request
import uuid

MODAL_DASHBOARD_URL = "https://modal.com/apps"
DEFAULT_TIMEOUT_SEC = 3600.0
_MIN_SAFE_TIMEOUT_SEC = 600.0
_CHUNK_BYTES = 262144  # 256 KB streaming chunk size

_OUTPUT_EXTS: dict[str, str] = {
    "flac16": ".flac",
    "flac24": ".flac",
    "alac": ".m4a",
    "wav24": ".wav",
    "m4a": ".m4a",
    "opus": ".opus",
}


def normalize_endpoint_url(raw_url: str) -> str:
    """Validate and normalize a Modal ASGI HTTPS/HTTP endpoint URL."""
    s = (raw_url or "").strip().rstrip("/")
    if not s:
        return ""
    parsed = urllib.parse.urlparse(s)
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        raise ValueError(f"Modal Endpoint URL không hợp lệ: {s}")
    if parsed.hostname == "modal.com" and "/apps/" in parsed.path:
        raise ValueError("Đây là link trang quản trị Modal Dashboard, hãy dán link Endpoint có đuôi .modal.run")
    return s


def load_saved_modal_config(settings_path: Path | None = None) -> dict[str, Any]:
    """Read Modal settings from upsample_settings.json using stdlib only (no AI imports)."""
    target = (
        Path(settings_path)
        if settings_path is not None
        else Path(__file__).resolve().parent.parent / "upsample_settings.json"
    )
    cfg: dict[str, Any] = {
        "modal_enabled": False,
        "modal_url": "",
        "modal_api_key": "",
        "modal_timeout": DEFAULT_TIMEOUT_SEC,
    }
    if not target.is_file():
        return cfg
    try:
        data = json.loads(target.read_text(encoding="utf-8"))
        if isinstance(data, dict):
            cfg["modal_enabled"] = bool(data.get("modal_enabled", False))
            cfg["modal_url"] = str(data.get("modal_url") or "").strip()
            cfg["modal_api_key"] = str(data.get("modal_api_key") or "").strip()
            try:
                t_val = float(data.get("modal_timeout", DEFAULT_TIMEOUT_SEC))
                cfg["modal_timeout"] = max(_MIN_SAFE_TIMEOUT_SEC, t_val)
            except (TypeError, ValueError):
                cfg["modal_timeout"] = DEFAULT_TIMEOUT_SEC
    except Exception:
        pass
    return cfg


def _open_conn(base_url: str, timeout: float) -> tuple[http.client.HTTPConnection, str]:
    parsed = urllib.parse.urlparse(base_url)
    host = parsed.hostname or ""
    if parsed.scheme == "https":
        port = parsed.port or 443
        ctx = ssl.create_default_context()
        conn: http.client.HTTPConnection = http.client.HTTPSConnection(host, port, timeout=timeout, context=ctx)
    else:
        port = parsed.port or 80
        conn = http.client.HTTPConnection(host, port, timeout=timeout)
    return conn, parsed.path.rstrip("/")


def _auth_headers(api_key: str) -> dict[str, str]:
    hdrs: dict[str, str] = {"User-Agent": "AudioUpsampler-ModalClient/1.9"}
    if api_key.strip():
        hdrs["X-API-Key"] = api_key.strip()
    return hdrs


def check_health(endpoint_url: str, api_key: str = "", timeout: float = 120.0) -> dict[str, Any]:
    """Query Modal ASGI /health endpoint (handles cold-start wakeup gracefully)."""
    base_u = normalize_endpoint_url(endpoint_url)
    if not base_u:
        raise ValueError("Chưa nhập Modal Endpoint URL.")
    req = urllib.request.Request(
        f"{base_u}/health",
        headers=_auth_headers(api_key),
        method="GET",
    )
    try:
        with urllib.request.urlopen(req, timeout=max(10.0, float(timeout))) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
            return json.loads(raw) if raw else {}
    except urllib.error.HTTPError as exc:
        try:
            err_body = exc.read().decode("utf-8", errors="replace")
        finally:
            exc.close()
        if exc.code in (401, 403):
            raise RuntimeError("Modal từ chối kết nối (401): sai X-API-Key.") from exc
        raise RuntimeError(f"Modal lỗi HTTP {exc.code}: {err_body or exc.reason}") from exc
    except urllib.error.URLError as exc:
        raise RuntimeError(f"Không kết nối được tới Modal ({base_u}): {exc.reason}") from exc


def offload_upsample(
    source: Path,
    output_dir: Path | None,
    endpoint_url: str,
    api_key: str = "",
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
    timeout: float = DEFAULT_TIMEOUT_SEC,
) -> Path | None:
    """Upload audio via multipart/form-data to Modal GPU, wait through cold start, and stream output back."""
    if cancel_event and cancel_event.is_set():
        raise InterruptedError("Đã hủy")

    src = Path(source).expanduser().resolve()
    if not src.is_file():
        raise FileNotFoundError(src)

    base_u = normalize_endpoint_url(endpoint_url)
    if not base_u:
        raise ValueError("Chưa cấu hình Modal Endpoint URL.")

    if output_format not in _OUTPUT_EXTS:
        raise ValueError(f"Định dạng đầu ra không hỗ trợ: {output_format}")

    target_dir = output_dir.expanduser().resolve() if output_dir else src.parent
    target_dir.mkdir(parents=True, exist_ok=True)
    ext_no_dot = _OUTPUT_EXTS[output_format].lstrip(".")
    suffix_parts: list[str] = []
    if sample_rate is not None and sample_rate > 0:
        suffix_parts.append(f"{sample_rate}Hz")
    elif sample_rate == -1:
        suffix_parts.append("smartHz")
    if clean != "off":
        suffix_parts.append(clean)
    if normalize:
        suffix_parts.append("norm")
    if not suffix_parts:
        suffix_parts.append(output_format)
    audio_fallback_name = f"{src.stem}_{'_'.join(suffix_parts)}.{ext_no_dot}"
    default_name = f"{src.stem}.rar" if package_rar else audio_fallback_name
    expected_dest = target_dir / default_name

    if not overwrite and skip_existing:
        stem_pat = f"{src.stem}"
        for cand in target_dir.glob(f"{stem_pat}*{_OUTPUT_EXTS[output_format]}") if not package_rar else target_dir.glob(f"{stem_pat}*.rar"):
            if cand.is_file() and cand.stat().st_size > 0:
                return None

    if expected_dest.exists() and expected_dest.stat().st_size > 0 and not overwrite:
        if skip_existing:
            return None
        raise FileExistsError(f"Đã tồn tại: {expected_dest} (bật Ghi đè để thay thế)")

    from concurrent.futures import ThreadPoolExecutor

    eff_timeout = max(_MIN_SAFE_TIMEOUT_SEC, float(timeout))
    lrc_ex: ThreadPoolExecutor | None = None
    lrc_fut: Any = None
    if package_rar:
        try:
            import lrc_packager

            lrc_ex = ThreadPoolExecutor(max_workers=1)
            lrc_fut = lrc_ex.submit(lrc_packager.prefetch_track_lyrics, src)
        except Exception:
            lrc_fut = None

    opts = {
        "clean": clean,
        "sample_rate": sample_rate,
        "output_format": output_format,
        "normalize": bool(normalize),
        "target_lufs": float(target_lufs),
        "ai_shifts": int(ai_shifts),
        "package_rar": False,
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
        "smart_retry": True,
    }
    opts_bytes = json.dumps(opts, ensure_ascii=False).encode("utf-8")

    boundary = f"----AudioUpsamplerModal{uuid.uuid4().hex}"
    b_bytes = boundary.encode("ascii")

    parts_pre: list[tuple[bytes, Path | None]] = []

    opt_header = (
        b"--" + b_bytes + b"\r\n"
        b'Content-Disposition: form-data; name="options"\r\n'
        b"Content-Type: application/json; charset=utf-8\r\n\r\n"
        + opts_bytes
        + b"\r\n"
    )
    parts_pre.append((opt_header, None))

    safe_src_name = src.name.replace('"', "_")
    file_header = (
        b"--" + b_bytes + b"\r\n"
        + f'Content-Disposition: form-data; name="file"; filename="{safe_src_name}"\r\n'.encode("utf-8")
        + b"Content-Type: application/octet-stream\r\n\r\n"
    )
    parts_pre.append((file_header, src))
    parts_pre.append((b"\r\n", None))

    has_ref = reference is not None and Path(reference).is_file()
    if has_ref and reference is not None:
        ref_p = Path(reference).expanduser().resolve()
        safe_ref_name = ref_p.name.replace('"', "_")
        ref_header = (
            b"--" + b_bytes + b"\r\n"
            + f'Content-Disposition: form-data; name="reference"; filename="{safe_ref_name}"\r\n'.encode("utf-8")
            + b"Content-Type: application/octet-stream\r\n\r\n"
        )
        parts_pre.append((ref_header, ref_p))
        parts_pre.append((b"\r\n", None))

    closing_boundary = b"--" + b_bytes + b"--\r\n"
    parts_pre.append((closing_boundary, None))

    total_body_len = sum(len(hdr) + (fpath.stat().st_size if fpath is not None else 0) for hdr, fpath in parts_pre)
    total_file_bytes = src.stat().st_size + (Path(reference).stat().st_size if has_ref and reference else 0)

    job_id = uuid.uuid4().hex[:16]
    conn, prefix = _open_conn(base_u, timeout=eff_timeout)
    active_conn: list[http.client.HTTPConnection] = [conn]
    part_path: Path | None = None
    completed = False
    try:
        active_conn[0].putrequest("POST", f"{prefix}/upsample")
        for k, v in _auth_headers(api_key).items():
            active_conn[0].putheader(k, v)
        active_conn[0].putheader("X-Job-Id", job_id)
        active_conn[0].putheader("Content-Type", f"multipart/form-data; boundary={boundary}")
        active_conn[0].putheader("Content-Length", str(total_body_len))
        active_conn[0].putheader("Connection", "close")
        active_conn[0].endheaders()

        if progress_cb:
            progress_cb(1.0, "Đang gửi lên Modal...")

        sent_file_bytes = 0
        for hdr, fpath in parts_pre:
            if cancel_event and cancel_event.is_set():
                raise InterruptedError("Đã hủy")
            active_conn[0].send(hdr)
            if fpath is not None:
                with fpath.open("rb") as fh:
                    while True:
                        if cancel_event and cancel_event.is_set():
                            raise InterruptedError("Đã hủy")
                        blk = fh.read(_CHUNK_BYTES)
                        if not blk:
                            break
                        active_conn[0].send(blk)
                        sent_file_bytes += len(blk)
                        if progress_cb and total_file_bytes > 0:
                            pct = 1.0 + (sent_file_bytes / float(total_file_bytes)) * 14.0
                            progress_cb(min(15.0, pct), "Đang gửi lên Modal...")

        if progress_cb:
            progress_cb(16.0, "Đang khởi động GPU trên Modal...")

        stop_hb = threading.Event()

        def _cold_start_heartbeat() -> None:
            t0 = time.monotonic()
            tick = 0
            last_st: dict[str, Any] | None = None
            while not stop_hb.wait(0.5):
                if cancel_event and cancel_event.is_set():
                    cancel_remote_job(base_u, api_key, job_id=job_id, timeout=3.0)
                    try:
                        active_conn[0].close()
                    except Exception:
                        pass
                    return
                tick += 1
                if tick % 4 == 1:
                    st = query_job_status(base_u, api_key, job_id=job_id, timeout=3.0)
                    if st is not None:
                        last_st = st
                elapsed = time.monotonic() - t0
                if stop_hb.is_set():
                    return
                if progress_cb:
                    if last_st is not None and last_st.get("active"):
                        rpct = max(0.0, min(100.0, float(last_st.get("pct", 0.0))))
                        stage = str(last_st.get("stage") or "").strip()
                        gpu_u = int(last_st.get("gpu_util") or 0)
                        pct = 18.0 + (rpct / 100.0) * 66.0
                        el_s = _fmt_elapsed(elapsed)
                        gpu_tag = f" | GPU {gpu_u}%" if gpu_u > 0 else ""
                        lbl = (
                            f"Modal GPU {rpct:.0f}% ({stage}){gpu_tag} | {el_s}"
                            if stage
                            else f"Modal GPU {rpct:.0f}%{gpu_tag} | {el_s}"
                        )
                    elif elapsed < 15.0:
                        lbl = f"Đang khởi động GPU trên Modal ({_fmt_elapsed(elapsed)})..."
                        pct = 16.0 + (elapsed / 15.0) * 1.9
                    else:
                        lbl = f"Modal GPU đang xử lý AI ({_fmt_elapsed(elapsed)})..."
                        pct = min(83.5, 18.0 + (elapsed - 15.0) * 0.45)
                    progress_cb(pct, lbl)

        hb_thread = threading.Thread(target=_cold_start_heartbeat, daemon=True)
        hb_thread.start()
        try:
            current_url = f"{base_u}/upsample"
            deadline = time.monotonic() + eff_timeout
            resp = active_conn[0].getresponse()
            for _ in range(36):
                if resp.status not in (301, 302, 303, 307, 308):
                    break
                if cancel_event and cancel_event.is_set():
                    raise InterruptedError("Đã hủy")
                loc = (resp.getheader("Location") or "").strip()
                if not loc:
                    break
                try:
                    resp.read()
                except Exception:
                    pass
                try:
                    active_conn[0].close()
                except Exception:
                    pass
                next_url = urllib.parse.urljoin(current_url, loc)
                rem_timeout = deadline - time.monotonic()
                if rem_timeout <= 0:
                    raise TimeoutError(f"Quá thời gian chờ Modal GPU ({int(eff_timeout)}s).")
                next_conn, _ = _open_conn(next_url, timeout=min(eff_timeout, max(30.0, rem_timeout)))
                active_conn[0] = next_conn
                current_url = next_url
                next_parsed = urllib.parse.urlparse(next_url)
                req_target = (next_parsed.path or "/") + (f"?{next_parsed.query}" if next_parsed.query else "")
                next_conn.putrequest("GET", req_target)
                for k, v in _auth_headers(api_key).items():
                    next_conn.putheader(k, v)
                next_conn.putheader("X-Job-Id", job_id)
                next_conn.putheader("Connection", "close")
                next_conn.endheaders()
                if cancel_event and cancel_event.is_set():
                    raise InterruptedError("Đã hủy")
                resp = next_conn.getresponse()
        finally:
            stop_hb.set()
            hb_thread.join(timeout=1.0)

        if cancel_event and cancel_event.is_set():
            raise InterruptedError("Đã hủy")

        if resp.status in (401, 403):
            raw_err = resp.read().decode("utf-8", errors="replace")
            raise RuntimeError(f"Modal từ chối kết nối ({resp.status}): sai X-API-Key. {raw_err}")
        if resp.status >= 400:
            raw_err = resp.read().decode("utf-8", errors="replace")
            raise RuntimeError(f"Modal GPU lỗi HTTP {resp.status}: {raw_err or resp.reason}")
        if resp.status != 200:
            raw_err = resp.read(512).decode("utf-8", errors="replace")
            raise RuntimeError(f"Modal GPU trả về mã HTTP không mong đợi {resp.status}: {raw_err or resp.reason}")

        out_name_hdr = resp.getheader("X-Output-Filename") or ""
        out_name = urllib.parse.unquote(out_name_hdr) if out_name_hdr else audio_fallback_name
        final_dest = target_dir / Path(out_name).name
        part_path = final_dest.with_name(final_dest.name + ".part")

        total_out = int(resp.getheader("Content-Length") or "0")
        expected_sha = (resp.getheader("X-Output-SHA256") or "").strip().lower()
        gpu_label = (resp.getheader("X-Modal-GPU") or "Modal GPU").strip()
        peak_gpu_u = (resp.getheader("X-Modal-Peak-GPU-Util") or "").strip()
        notes_b64 = (resp.getheader("X-Processing-Notes") or "").strip()

        h = hashlib.sha256()
        recvd = 0
        with part_path.open("wb") as out_fh:
            while True:
                if cancel_event and cancel_event.is_set():
                    raise InterruptedError("Đã hủy")
                blk = resp.read(_CHUNK_BYTES)
                if not blk:
                    break
                out_fh.write(blk)
                h.update(blk)
                recvd += len(blk)
                if progress_cb:
                    if total_out > 0:
                        pct = 85.0 + (recvd / float(total_out)) * 15.0
                    else:
                        pct = 92.0
                    progress_cb(min(99.9, pct), "Đang tải kết quả từ Modal...")

        if recvd == 0:
            raise RuntimeError("Modal GPU trả về tệp rỗng (0 bytes).")
        if expected_sha and h.hexdigest().lower() != expected_sha:
            raise RuntimeError("Lỗi kiểm tra toàn vẹn SHA-256 khi tải file từ Modal.")

        os.replace(part_path, final_dest)
        part_path = None
        if progress_cb:
            progress_cb(100.0, gpu_label)

        if info_out is not None:
            remote_notes: list[str] = []
            if notes_b64:
                try:
                    decoded = json.loads(base64.b64decode(notes_b64.encode("ascii")).decode("utf-8"))
                    if isinstance(decoded, list):
                        remote_notes = [str(n) for n in decoded if n]
                except Exception:
                    pass
            prefix_tag = (
                f"ModalGPU({gpu_label}, peak {peak_gpu_u}%)"
                if (peak_gpu_u.isdigit() and int(peak_gpu_u) > 0)
                else f"ModalGPU({gpu_label})"
            )
            info_out.append(f"{prefix_tag}, {', '.join(remote_notes)}" if remote_notes else prefix_tag)
        if package_rar:
            import lrc_packager

            if progress_cb:
                progress_cb(98.5, "lyric + RAR")
            prefetched_lrc: Any = None
            if lrc_fut is not None:
                try:
                    prefetched_lrc = lrc_fut.result(timeout=5.0)
                except Exception:
                    prefetched_lrc = None
            rar_path, pkg_note = lrc_packager.package_track_to_rar(
                final_dest,
                target_dir,
                source_path=src,
                overwrite=overwrite,
                prefetched=prefetched_lrc,
            )
            if info_out is not None:
                if info_out:
                    info_out[0] = f"{info_out[0]}, {pkg_note}"
                else:
                    info_out.append(pkg_note)
            completed = True
            return rar_path
        completed = True
        return final_dest
    except Exception:
        if part_path is not None:
            part_path.unlink(missing_ok=True)
        if not completed:
            cancel_remote_job(base_u, api_key, job_id=job_id, timeout=3.0)
        if cancel_event and cancel_event.is_set():
            raise InterruptedError("Đã hủy")
        raise
    finally:
        if lrc_ex is not None:
            lrc_ex.shutdown(wait=False)
        try:
            active_conn[0].close()
        except Exception:
            pass


_SUBPROCESS_FLAGS = getattr(subprocess, "CREATE_NO_WINDOW", 0) if os.name == "nt" else 0


def _fmt_elapsed(sec: float) -> str:
    s = max(0, int(sec))
    if s < 60:
        return f"{s}s"
    return f"{s // 60}p{s % 60:02d}s"


def query_job_status(
    endpoint_url: str,
    api_key: str = "",
    job_id: str = "",
    timeout: float = 4.0,
) -> dict[str, Any] | None:
    """Query GET /status/<job_id> for real-time Modal GPU progress."""
    if not job_id:
        return None
    try:
        base_u = normalize_endpoint_url(endpoint_url)
    except Exception:
        return None
    if not base_u:
        return None
    req = urllib.request.Request(
        f"{base_u}/status/{urllib.parse.quote(job_id)}",
        headers=_auth_headers(api_key),
        method="GET",
    )
    try:
        with urllib.request.urlopen(req, timeout=max(1.0, float(timeout))) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
            data = json.loads(raw) if raw else None
            return data if isinstance(data, dict) else None
    except urllib.error.HTTPError as exc:
        exc.close()
        return None
    except Exception:
        return None


def cancel_remote_job(
    endpoint_url: str,
    api_key: str = "",
    *,
    job_id: str = "",
    timeout: float = 5.0,
) -> bool:
    """Send POST /cancel (or /cancel/<job_id>) to immediately abort remote Modal processing."""
    try:
        base_u = normalize_endpoint_url(endpoint_url)
    except Exception:
        return False
    if not base_u:
        return False
    suffix = f"/cancel/{urllib.parse.quote(job_id)}" if job_id else "/cancel"
    req = urllib.request.Request(
        f"{base_u}{suffix}",
        data=b"",
        headers=_auth_headers(api_key),
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=max(1.0, float(timeout))) as resp:
            return 200 <= resp.status < 300
    except urllib.error.HTTPError as exc:
        exc.close()
        return False
    except Exception:
        return False


def stop_modal_containers(
    app_name: str = "audio-upsampler-gpu",
    timeout: float = 15.0,
) -> int:
    """Stop all active Modal containers belonging to app_name immediately ($0/s)."""
    try:
        res = subprocess.run(
            [sys.executable, "-m", "modal", "container", "list", "--json"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            creationflags=_SUBPROCESS_FLAGS,
            timeout=timeout,
        )
    except Exception:
        return 0
    if res.returncode != 0 or not res.stdout:
        return 0
    idx = res.stdout.find("[")
    if idx < 0:
        return 0
    try:
        items = json.loads(res.stdout[idx:])
    except Exception:
        return 0
    if not isinstance(items, list):
        return 0

    target_low = app_name.strip().lower()
    stopped = 0
    for item in items:
        if not isinstance(item, dict):
            continue
        name_val = str(
            item.get("App Name")
            or item.get("app_name")
            or item.get("Description")
            or item.get("description")
            or ""
        ).lower()
        cid = str(
            item.get("Container ID")
            or item.get("container_id")
            or item.get("id")
            or ""
        ).strip()
        if cid and target_low in name_val:
            try:
                sr = subprocess.run(
                    [sys.executable, "-m", "modal", "container", "stop", "-y", cid],
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    creationflags=_SUBPROCESS_FLAGS,
                    timeout=timeout,
                )
                if sr.returncode == 0:
                    stopped += 1
            except Exception:
                pass
    return stopped


def abort_modal_completely(
    endpoint_url: str,
    api_key: str = "",
    *,
    app_name: str = "audio-upsampler-gpu",
) -> dict[str, Any]:
    """Cancel active remote HTTP jobs and stop all live Modal containers."""
    remote_ok = cancel_remote_job(endpoint_url, api_key, timeout=4.0) if endpoint_url else False
    if remote_ok:
        time.sleep(0.8)
    stopped = stop_modal_containers(app_name=app_name, timeout=15.0)
    return {"remote_cancelled": remote_ok, "containers_stopped": stopped}
