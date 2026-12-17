"""Modal Serverless GPU FastAPI ASGI server for AudioUpsampler."""

import asyncio
import base64
import hashlib
import hmac
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from typing import Any
import urllib.parse
import uuid

_CORE_DIR = Path(__file__).resolve().parent
_ROOT_DIR = _CORE_DIR.parent
for _p in (str(_ROOT_DIR), str(_CORE_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

try:
    from fastapi import FastAPI, File, Form, Header, HTTPException, Request, UploadFile
    from fastapi.responses import JSONResponse, StreamingResponse
    from starlette.background import BackgroundTask
except ImportError:  # pragma: no cover - optional on local Windows client
    FastAPI = File = Form = Header = HTTPException = Request = UploadFile = None  # type: ignore[assignment]
    JSONResponse = StreamingResponse = BackgroundTask = None  # type: ignore[assignment]

APP_NAME = "audio-upsampler-gpu"
VOLUME_NAME = "audio-upsampler-models"
SECRET_NAME = "audio-upsampler-api-key"
VOLUME_MOUNT_PATH = "/vol"
MODELS_MOUNT_PATH = "/app/models"
GPU_TYPE = os.environ.get("MODAL_GPU_TYPE", "L4")
SCALEDOWN_WINDOW = 2
TIMEOUT_SECONDS = 3600
_CHUNK_BYTES = 262144  # 256 KB streaming chunk

_JOBS_LOCK = threading.Lock()
_ACTIVE_JOBS: dict[str, dict[str, Any]] = {}


def cancel_active_jobs(job_id: str | None = None) -> int:
    """Cancel active Modal GPU jobs and kill their FFmpeg subprocesses immediately."""
    import pipeline

    cancelled = 0
    targets: list[dict[str, Any]] = []
    with _JOBS_LOCK:
        if job_id:
            entry = _ACTIVE_JOBS.get(job_id)
            if entry is not None:
                targets.append(entry)
        else:
            targets.extend(_ACTIVE_JOBS.values())
    for entry in targets:
        ev: threading.Event = entry["cancel_event"]
        ev.set()
        proc_lock: Any = entry["proc_lock"]
        proc_reg: list[Any] = entry["proc_registry"]
        with proc_lock:
            for proc in list(proc_reg):
                pipeline._kill_process_tree(proc)
        cancelled += 1
    return cancelled


def _ensure_models_symlink(
    vol_root: Path = Path(VOLUME_MOUNT_PATH),
    target_link: Path = Path(MODELS_MOUNT_PATH),
) -> Path:
    """Point /app/models to /vol/models (when uploaded as models/) or /vol."""
    src = (vol_root / "models") if (vol_root / "models").is_dir() else vol_root
    target_link.parent.mkdir(parents=True, exist_ok=True)
    if target_link.is_symlink():
        if target_link.resolve() == src.resolve():
            return src
        target_link.unlink()
    elif target_link.exists():
        shutil.rmtree(target_link, ignore_errors=True)
    os.symlink(str(src), str(target_link))
    return src


def _safe_filename(name: str, fallback: str = "audio.wav") -> str:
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
    return f"Modal {GPU_TYPE}"


def _query_gpu_stats() -> tuple[int, int, int] | None:
    """Return (gpu_util_pct, mem_used_mib, mem_total_mib) via nvidia-smi."""
    if not shutil.which("nvidia-smi"):
        return None
    try:
        res = subprocess.run(
            ["nvidia-smi", "--query-gpu=utilization.gpu,memory.used,memory.total", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=2,
        )
        if res.returncode == 0 and res.stdout.strip():
            parts = [p.strip() for p in res.stdout.strip().splitlines()[0].split(",")]
            if len(parts) >= 3:
                return int(float(parts[0])), int(float(parts[1])), int(float(parts[2]))
    except Exception:
        pass
    return None


def _safe_move(src: Path, dst: Path) -> None:
    """Move src to dst safely across FUSE/Modal Volume boundaries."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.replace(src, dst)
    except OSError:
        shutil.copy2(src, dst)
        src.unlink(missing_ok=True)


def plan_parallel_chunks(
    duration_sec: float,
    min_sec: float = 480.0,
    max_chunks: int = 8,
    overlap_sec: float = 2.0,
    target_chunk_sec: float = 600.0,
) -> list[tuple[float, float]]:
    """Split audio (>= min_sec) into overlapping (start_sec, dur_sec) slices for up to 8x GPU execution."""
    if duration_sec < min_sec or duration_sec <= overlap_sec * 4:
        return []
    n = min(max(2, int(max_chunks)), max(2, math.ceil(duration_sec / max(120.0, float(target_chunk_sec)))))
    step = duration_sec / float(n)
    slices: list[tuple[float, float]] = []
    for i in range(n):
        start = max(0.0, i * step - (overlap_sec if i > 0 else 0.0))
        end = min(duration_sec, (i + 1) * step + (overlap_sec if i < n - 1 else 0.0))
        slices.append((round(start, 3), round(max(1.0, end - start), 3)))
    return slices


def stitch_wav_chunks(chunk_wavs: list[Path], out_wav: Path, overlap_sec: float = 2.0) -> Path:
    """Crossfade-stitch parallel GPU WAV chunks seamlessly into out_wav using FFmpeg."""
    if not chunk_wavs:
        raise ValueError("Không có đoạn WAV nào để ghép.")
    out_wav.parent.mkdir(parents=True, exist_ok=True)
    if len(chunk_wavs) == 1:
        shutil.copy2(chunk_wavs[0], out_wav)
        return out_wav
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise RuntimeError("Không tìm thấy FFmpeg để ghép các đoạn âm thanh.")
    cmd = [ffmpeg, "-hide_banner", "-nostdin", "-y", "-v", "error"]
    for p in chunk_wavs:
        cmd += ["-i", str(p)]
    cf_dur = max(0.1, float(overlap_sec) * 2.0)
    filter_parts: list[str] = []
    prev_lbl = "0:a:0"
    for idx in range(1, len(chunk_wavs)):
        out_lbl = "aout" if idx == len(chunk_wavs) - 1 else f"m{idx}"
        filter_parts.append(f"[{prev_lbl}][{idx}:a:0]acrossfade=d={cf_dur:.3f}:c1=tri:c2=tri[{out_lbl}]")
        prev_lbl = out_lbl
    cmd += [
        "-filter_complex", ";".join(filter_parts),
        "-map", "[aout]",
        "-c:a", "pcm_s24le", "-rf64", "auto",
        str(out_wav),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
    if res.returncode or not out_wav.is_file() or out_wav.stat().st_size == 0:
        raise RuntimeError(res.stderr.strip() or "FFmpeg ghép các đoạn song song thất bại")
    return out_wav


def _snapshot_cache_files(*dirs: Path) -> set[str]:
    found: set[str] = set()
    for d in dirs:
        if d.is_dir():
            for p in d.rglob("*"):
                if p.is_file() and not p.name.startswith("."):
                    found.add(str(p))
    return found


def verify_api_key(provided_key: str | None, expected_key: str | None = None) -> bool:
    """Constant-time validation of X-API-Key against expected secret."""
    exp = expected_key
    if exp is None:
        exp = os.environ.get("AUDIO_UPSAMPLER_API_KEY") or os.environ.get("MODAL_API_KEY") or ""
    exp_s = str(exp).strip()
    if not exp_s:
        return True
    prov_s = str(provided_key or "").strip()
    if not prov_s:
        return False
    return hmac.compare_digest(prov_s, exp_s)


def parse_upsample_options(
    raw_json: str | None = None,
    form_fields: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Normalize multipart options JSON and form fields into pipeline kwargs."""
    parsed: dict[str, Any] = {}
    if raw_json:
        try:
            loaded = json.loads(raw_json)
            if isinstance(loaded, dict):
                parsed.update(loaded)
        except Exception as exc:
            raise ValueError(f"Tham số options JSON không hợp lệ: {exc}") from exc
    if form_fields:
        parsed.update(form_fields)

    sr_raw = parsed.get("sample_rate", 48000)
    sample_rate = None if sr_raw is None else int(sr_raw)
    return {
        "clean": str(parsed.get("clean", "auto")),
        "sample_rate": sample_rate,
        "output_format": str(parsed.get("output_format", "flac16")),
        "normalize": bool(parsed.get("normalize", False)),
        "target_lufs": float(parsed.get("target_lufs", -14.0)),
        "ai_shifts": int(parsed.get("ai_shifts", 1)),
        "trim_silence": bool(parsed.get("trim_silence", False)),
        "run_qa": bool(parsed.get("run_qa", False)),
        "package_rar": bool(parsed.get("package_rar", False)),
        "auto_fade": bool(parsed.get("auto_fade", False)),
        "fix_tags": bool(parsed.get("fix_tags", False)),
        "auto_stereo_fix": bool(parsed.get("auto_stereo_fix", False)),
        "auto_mood_tag": bool(parsed.get("auto_mood_tag", False)),
        "podcast_polish": bool(parsed.get("podcast_polish", False)),
        "auto_dehum": bool(parsed.get("auto_dehum", False)),
        "auto_declip": bool(parsed.get("auto_declip", False)),
        "auto_monobass": bool(parsed.get("auto_monobass", False)),
        "analog_warmth": str(parsed.get("analog_warmth", "")),
        "ultra_smooth": bool(parsed.get("ultra_smooth", False)),
        "auto_bpm_key": bool(parsed.get("auto_bpm_key", False)),
        "smart_retry": bool(parsed.get("smart_retry", True)),
    }


def execute_upsample_job(
    input_path: Path,
    output_dir: Path,
    options: dict[str, Any],
    *,
    reference_path: Path | None = None,
    cancel_event: threading.Event | None = None,
    proc_registry: list[Any] | None = None,
    proc_lock: Any = None,
    progress_cb: Any = None,
    compute_sha256: bool = True,
    include_notes: bool = True,
) -> tuple[Path, list[str], str]:
    """Run upsample_with_smart_retry on input_path and return (dest_path, notes, sha256_hex)."""
    import pipeline

    output_dir.mkdir(parents=True, exist_ok=True)
    notes: list[str] = []
    dest = pipeline.upsample_with_smart_retry(
        input_path,
        output_dir,
        options.get("sample_rate", 48000),
        True,
        str(options.get("clean", "auto")),
        bool(options.get("normalize", False)),
        notes if include_notes else None,
        str(options.get("output_format", "flac16")),
        smart_retry=bool(options.get("smart_retry", True)),
        cancel_event=cancel_event,
        proc_registry=proc_registry,
        proc_lock=proc_lock,
        progress_cb=progress_cb,
        skip_existing=False,
        ai_shifts=int(options.get("ai_shifts", 1)),
        reference=reference_path,
        package_rar=bool(options.get("package_rar", False)) if (os.name == "nt" or shutil.which("rar")) else False,
        target_lufs=float(options.get("target_lufs", -14.0)),
        trim_silence=bool(options.get("trim_silence", False)),
        run_qa=bool(options.get("run_qa", False)),
        auto_fade=bool(options.get("auto_fade", False)),
        fix_tags=bool(options.get("fix_tags", False)),
        auto_stereo_fix=bool(options.get("auto_stereo_fix", False)),
        auto_mood_tag=bool(options.get("auto_mood_tag", False)),
        podcast_polish=bool(options.get("podcast_polish", False)),
        auto_dehum=bool(options.get("auto_dehum", False)),
        auto_declip=bool(options.get("auto_declip", False)),
        auto_monobass=bool(options.get("auto_monobass", False)),
        analog_warmth=str(options.get("analog_warmth", "")),
        ultra_smooth=bool(options.get("ultra_smooth", False)),
        auto_bpm_key=bool(options.get("auto_bpm_key", False)),
        routing_duration_sec=float(options.get("routing_duration_sec", 0.0) or 0.0),
    )
    if dest is None or not dest.is_file():
        raise RuntimeError("Modal GPU không tạo được tệp đầu ra.")

    if not compute_sha256:
        return dest, notes, ""

    h = hashlib.sha256()
    with dest.open("rb") as fh:
        while True:
            blk = fh.read(_CHUNK_BYTES)
            if not blk:
                break
            h.update(blk)
    return dest, notes, h.hexdigest()


def build_fastapi_app() -> Any:
    """Create the FastAPI ASGI application for Modal deployment."""
    if FastAPI is None:
        raise RuntimeError("Thiếu fastapi/python-multipart để chạy Modal ASGI server.")
    import pipeline

    web = FastAPI(title="AudioUpsampler Modal Serverless GPU", version="1.9.0")

    def _check_key(x_api_key: str | None) -> None:
        if not verify_api_key(x_api_key):
            raise HTTPException(status_code=401, detail="Sai X-API-Key xác thực.")

    @web.get("/health")
    def health(x_api_key: str | None = Header(default=None, alias="X-API-Key")) -> dict[str, Any]:
        _check_key(x_api_key)
        m_dir = Path(MODELS_MOUNT_PATH)
        if m_dir.is_dir():
            n_onnx = sum(1 for _ in m_dir.rglob("*.onnx"))
            ready_txt = f"Worker Pool: {GPU_TYPE} (tối đa 8×GPU, tự tắt {SCALEDOWN_WINDOW}s) | {n_onnx} mô hình ONNX"
        else:
            ready_txt = pipeline.get_ai_runtime_summary()
        return {
            "ok": True,
            "gpu": f"Modal {GPU_TYPE} (Worker Pool)",
            "gpu_type": GPU_TYPE,
            "scaledown_window": SCALEDOWN_WINDOW,
            "timeout": TIMEOUT_SECONDS,
            "models_ready": ready_txt,
            "version": "1.9.0",
        }

    @web.post("/cancel")
    def cancel_all_endpoint(x_api_key: str | None = Header(default=None, alias="X-API-Key")) -> dict[str, Any]:
        _check_key(x_api_key)
        cnt = cancel_active_jobs(None)
        return {"ok": True, "cancelled": cnt}

    @web.post("/cancel/{job_id}")
    def cancel_job_endpoint(job_id: str, x_api_key: str | None = Header(default=None, alias="X-API-Key")) -> dict[str, Any]:
        _check_key(x_api_key)
        cnt = cancel_active_jobs(job_id)
        return {"ok": True, "cancelled": cnt}

    @web.get("/status/{job_id}")
    def status_job_endpoint(job_id: str, x_api_key: str | None = Header(default=None, alias="X-API-Key")) -> dict[str, Any]:
        _check_key(x_api_key)
        with _JOBS_LOCK:
            entry = _ACTIVE_JOBS.get(job_id)
            if entry is not None:
                return {
                    "ok": True,
                    "active": True,
                    "pct": float(entry.get("pct", 0.0)),
                    "stage": str(entry.get("stage", "")),
                    "elapsed": round(time.monotonic() - float(entry.get("started_at", time.monotonic())), 1),
                    "gpu_util": int(entry.get("gpu_util", 0)),
                    "peak_gpu_util": int(entry.get("peak_gpu_util", 0)),
                    "gpu_mem": str(entry.get("gpu_mem", "")),
                }
        return {"ok": True, "active": False, "pct": 0.0, "stage": "", "elapsed": 0.0, "gpu_util": 0, "peak_gpu_util": 0, "gpu_mem": ""}

    @web.post("/upsample")
    async def upsample_endpoint(
        request: Request,
        file: UploadFile = File(...),
        options: str = Form("{}"),
        reference: UploadFile | None = File(default=None),
        x_api_key: str | None = Header(default=None, alias="X-API-Key"),
        x_job_id: str | None = Header(default=None, alias="X-Job-Id"),
    ) -> Any:
        _check_key(x_api_key)
        try:
            opts = parse_upsample_options(options)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        job_id = (x_job_id or "").strip() or uuid.uuid4().hex[:16]
        cancel_ev = threading.Event()
        proc_reg: list[Any] = []
        proc_lock = threading.Lock()
        with _JOBS_LOCK:
            _ACTIVE_JOBS[job_id] = {
                "cancel_event": cancel_ev,
                "proc_registry": proc_reg,
                "proc_lock": proc_lock,
                "pct": 0.0,
                "stage": "Đang nhận file...",
                "started_at": time.monotonic(),
                "gpu_util": 0,
                "peak_gpu_util": 0,
                "gpu_mem": "",
            }

        def _on_progress(pct: float, stage: str = "") -> None:
            clamped = max(0.0, min(100.0, float(pct)))
            with _JOBS_LOCK:
                entry = _ACTIVE_JOBS.get(job_id)
                if entry is not None:
                    entry["pct"] = clamped
                    if stage:
                        entry["stage"] = str(stage)

        work_dir = Path(tempfile.mkdtemp(prefix="modal_job_"))
        try:
            in_name = _safe_filename(file.filename or "input.wav", "input.wav")
            in_path = work_dir / "input" / in_name
            in_path.parent.mkdir(parents=True, exist_ok=True)
            with in_path.open("wb") as fh:
                while True:
                    if cancel_ev.is_set() or await request.is_disconnected():
                        cancel_active_jobs(job_id)
                        raise InterruptedError("Đã hủy")
                    chunk = await file.read(_CHUNK_BYTES)
                    if not chunk:
                        break
                    fh.write(chunk)

            ref_path: Path | None = None
            if reference is not None and reference.filename:
                ref_name = _safe_filename(reference.filename, "reference.wav")
                ref_path = work_dir / "ref" / ref_name
                ref_path.parent.mkdir(parents=True, exist_ok=True)
                with ref_path.open("wb") as rfh:
                    while True:
                        if cancel_ev.is_set() or await request.is_disconnected():
                            cancel_active_jobs(job_id)
                            raise InterruptedError("Đã hủy")
                        chunk = await reference.read(_CHUNK_BYTES)
                        if not chunk:
                            break
                        rfh.write(chunk)

            out_dir = work_dir / "output"
            stop_mon = asyncio.Event()

            async def _watch_disconnect() -> None:
                sample_tick = 0
                while not stop_mon.is_set():
                    try:
                        if await request.is_disconnected():
                            cancel_active_jobs(job_id)
                            return
                    except Exception:
                        return
                    sample_tick += 1
                    if sample_tick % 4 == 1 and shutil.which("nvidia-smi"):
                        stats = await asyncio.to_thread(_query_gpu_stats)
                        if stats is not None:
                            u_pct, m_used, m_tot = stats
                            mem_txt = f"{m_used}/{m_tot}MiB" if m_tot > 0 else ""
                            with _JOBS_LOCK:
                                entry = _ACTIVE_JOBS.get(job_id)
                                if entry is not None:
                                    entry["gpu_util"] = u_pct
                                    if u_pct > int(entry.get("peak_gpu_util", 0)):
                                        entry["peak_gpu_util"] = u_pct
                                    if mem_txt:
                                        entry["gpu_mem"] = mem_txt
                    await asyncio.sleep(0.4)

            mon_task = asyncio.create_task(_watch_disconnect())
            _on_progress(1.0, "Đang khởi chạy AI trên GPU...")
            cache_before = _snapshot_cache_files(Path("/vol/models_fp16"), Path("/vol/trt_cache_l4"))
            worker_gpu_label = ""
            try:
                slices: list[tuple[float, float]] = []
                dur_sec = 0.0
                if modal is not None and opts.get("clean") != "off":
                    try:
                        from pcm_stream import probe_duration_sec

                        dur_sec = await asyncio.to_thread(probe_duration_sec, in_path)
                        if dur_sec >= 1800.0 and int(opts.get("ai_shifts", 1)) > 1:
                            opts["ai_shifts"] = 1
                        if ref_path is None:
                            min_par = float(os.environ.get("MODAL_PARALLEL_MIN_SEC", "480"))
                            max_chk = max(2, int(os.environ.get("MODAL_PARALLEL_MAX_CHUNKS", "8")))
                            slices = plan_parallel_chunks(dur_sec, min_sec=min_par, max_chunks=max_chk)
                    except Exception:
                        slices = []

                if modal is not None and opts.get("clean") != "off" and ref_path is None:
                    ffmpeg_exe = shutil.which("ffmpeg") or "ffmpeg"
                    vol_job_dir = Path(VOLUME_MOUNT_PATH) / "_jobs" / job_id
                    vol_job_dir.mkdir(parents=True, exist_ok=True)
                    slice_dir = work_dir / "slices"
                    slice_dir.mkdir(parents=True, exist_ok=True)

                    c_opts = dict(opts)
                    c_opts["output_format"] = "flac24"
                    c_opts["normalize"] = False
                    c_opts["auto_fade"] = False
                    c_opts["trim_silence"] = False
                    c_opts["run_qa"] = False
                    c_opts["fix_tags"] = False
                    c_opts["package_rar"] = False
                    c_opts["auto_declip"] = False
                    c_opts["auto_stereo_fix"] = False
                    c_opts["auto_dehum"] = False
                    c_opts["auto_monobass"] = False
                    c_opts["auto_mood_tag"] = False
                    c_opts["ultra_smooth"] = False
                    c_opts["auto_bpm_key"] = False
                    c_opts["podcast_polish"] = False
                    c_opts["analog_warmth"] = ""
                    c_opts["sample_rate"] = 48000
                    c_opts["routing_duration_sec"] = float(dur_sec)

                    try:
                        worker_notes: list[str] = []
                        if len(slices) >= 2:
                            n_slices = len(slices)
                            _on_progress(4.0, f"Đẩy bản gốc lên Volume, chạy song song {n_slices}×{GPU_TYPE}...")
                            in_rel = f"_jobs/{job_id}/in_full{in_path.suffix or '.bin'}"
                            await asyncio.to_thread(shutil.copy2, in_path, Path(VOLUME_MOUNT_PATH) / in_rel)
                            await models_volume.commit.aio()

                            slice_tasks = [
                                (job_id, s_idx, in_rel, f"_jobs/{job_id}/out_{s_idx}.flac", c_opts, float(s_start), float(s_dur))
                                for s_idx, (s_start, s_dur) in enumerate(slices)
                            ]
                            _on_progress(12.0, f"{n_slices}×{GPU_TYPE} đang xử lý song song...")
                            done_cnt = 0
                            out_rels: dict[int, str] = {}
                            peak_gpu_acc = 0
                            async for c_idx, out_rel, c_notes, w_gpu, w_peak in process_chunk_worker.starmap.aio(
                                slice_tasks, order_outputs=False
                            ):
                                done_cnt += 1
                                out_rels[int(c_idx)] = str(out_rel)
                                if w_gpu:
                                    worker_gpu_label = w_gpu
                                if int(w_peak) > peak_gpu_acc:
                                    peak_gpu_acc = int(w_peak)
                                if not worker_notes and c_notes:
                                    worker_notes = list(c_notes)
                                _on_progress(
                                    12.0 + (done_cnt / float(n_slices)) * 60.0,
                                    f"{n_slices}×{GPU_TYPE}: xong {done_cnt}/{n_slices} đoạn...",
                                )

                            await models_volume.reload.aio()
                            chunk_outs = [Path(VOLUME_MOUNT_PATH) / out_rels[i] for i in range(n_slices)]
                            stitched_in = work_dir / f"{in_path.stem}_ai.wav"
                            _on_progress(75.0, "Đang ghép & nén FLAC 24-bit...")
                            await asyncio.to_thread(stitch_wav_chunks, chunk_outs, stitched_in, 2.0)
                            ai_tag = f"MultiGPU({n_slices}x{GPU_TYPE}+{opts.get('clean')})"
                        else:
                            in_rel = f"_jobs/{job_id}/in_0{in_path.suffix}"
                            out_rel = f"_jobs/{job_id}/out_0.flac"
                            await asyncio.to_thread(shutil.copy2, in_path, Path(VOLUME_MOUNT_PATH) / in_rel)
                            await models_volume.commit.aio()
                            _on_progress(12.0, f"{GPU_TYPE} đang chạy AI...")
                            _c_idx, out_rel_ret, c_notes, w_gpu, peak_gpu_acc = await process_chunk_worker.remote.aio(
                                job_id, 0, in_rel, out_rel, c_opts
                            )
                            if w_gpu:
                                worker_gpu_label = w_gpu
                            worker_notes = list(c_notes or [])
                            await models_volume.reload.aio()
                            stitched_in = work_dir / f"{in_path.stem}_ai.flac"
                            _safe_move(Path(VOLUME_MOUNT_PATH) / out_rel_ret, stitched_in)
                            ai_tag = ""

                        with _JOBS_LOCK:
                            entry = _ACTIVE_JOBS.get(job_id)
                            if entry is not None and peak_gpu_acc > int(entry.get("peak_gpu_util", 0)):
                                entry["peak_gpu_util"] = peak_gpu_acc

                        final_opts = dict(opts)
                        final_opts["clean"] = "off"
                        dest, notes, sha256_hex = await asyncio.to_thread(
                            execute_upsample_job,
                            stitched_in,
                            out_dir,
                            final_opts,
                            reference_path=None,
                            cancel_event=cancel_ev,
                            proc_registry=proc_reg,
                            proc_lock=proc_lock,
                            progress_cb=lambda p, sp: _on_progress(75.0 + p * 0.24, sp),
                        )
                        if ai_tag:
                            notes.insert(0, ai_tag)
                        elif worker_notes:
                            notes.insert(0, worker_notes[0])
                    finally:
                        shutil.rmtree(vol_job_dir, ignore_errors=True)
                        try:
                            await models_volume.commit.aio()
                        except Exception:
                            pass
                else:
                    dest, notes, sha256_hex = await asyncio.to_thread(
                        execute_upsample_job,
                        in_path,
                        out_dir,
                        opts,
                        reference_path=ref_path,
                        cancel_event=cancel_ev,
                        proc_registry=proc_reg,
                        proc_lock=proc_lock,
                        progress_cb=_on_progress,
                    )
            finally:
                stop_mon.set()
                mon_task.cancel()
        except InterruptedError:
            shutil.rmtree(work_dir, ignore_errors=True)
            return JSONResponse(status_code=499, content={"detail": "Job cancelled"})
        except HTTPException:
            shutil.rmtree(work_dir, ignore_errors=True)
            raise
        except Exception as exc:
            shutil.rmtree(work_dir, ignore_errors=True)
            raise HTTPException(status_code=500, detail=f"Modal GPU xử lý lỗi: {exc}") from exc
        finally:
            with _JOBS_LOCK:
                job_meta = _ACTIVE_JOBS.pop(job_id, None) or {}
        if modal is not None:
            cache_after = _snapshot_cache_files(Path("/vol/models_fp16"), Path("/vol/trt_cache_l4"))
            if cache_after - cache_before:
                try:
                    await models_volume.commit.aio()
                except Exception:
                    pass
        peak_gpu_util = int(job_meta.get("peak_gpu_util", 0))
        gpu_mem_str = str(job_meta.get("gpu_mem", ""))

        def _iter_file() -> Any:
            with dest.open("rb") as fh:
                while True:
                    blk = fh.read(_CHUNK_BYTES)
                    if not blk:
                        break
                    yield blk

        quoted_name = urllib.parse.quote(dest.name)
        notes_b64 = base64.b64encode(json.dumps(notes, ensure_ascii=False).encode("utf-8")).decode("ascii")
        headers = {
            "Content-Disposition": f"attachment; filename*=UTF-8''{quoted_name}",
            "Content-Length": str(dest.stat().st_size),
            "X-Output-Filename": quoted_name,
            "X-Output-SHA256": sha256_hex,
            "X-Processing-Notes": notes_b64,
            "X-Modal-GPU": worker_gpu_label or _detect_gpu_name(),
            "X-Modal-Peak-GPU-Util": str(peak_gpu_util),
            "X-Modal-GPU-Mem": gpu_mem_str,
        }
        return StreamingResponse(
            _iter_file(),
            media_type="application/octet-stream",
            headers=headers,
            background=BackgroundTask(shutil.rmtree, work_dir, True),
        )

    return web


try:
    import modal  # type: ignore[import-not-found]
except ImportError:  # pragma: no cover - optional on local Windows client
    modal = None


if modal is not None:  # pragma: no cover - executed on Modal deploy/cloud
    from concurrent.futures import ThreadPoolExecutor

    cpu_image = (
        modal.Image.debian_slim(python_version="3.11")
        .apt_install("ffmpeg")
        .pip_install(
            "numpy",
            "fastapi[standard]>=0.115.0",
            "python-multipart",
        )
        .env({
            "AUDIO_FLAC_COMPRESSION_LEVEL": "5",
            "MODAL_PARALLEL_MIN_SEC": "480",
            "MODAL_PARALLEL_MAX_CHUNKS": "8",
        })
        .add_local_dir(
            str(_CORE_DIR),
            remote_path="/app/core",
            ignore=["__pycache__", "*.pyc"],
        )
    )
    gpu_image = (
        modal.Image.from_registry("nvidia/cuda:12.4.1-cudnn-runtime-ubuntu22.04", add_python="3.11")
        .apt_install("ffmpeg")
        .pip_install(
            "numpy",
            "onnxruntime-gpu==1.22.0",
            "onnx==1.17.0",
            "onnxconverter-common>=1.14.0",
            "fastapi[standard]>=0.115.0",
            "python-multipart",
        )
        .env({
            "LD_LIBRARY_PATH": "/usr/local/cuda/lib64:/usr/lib/x86_64-linux-gnu",
            "AUDIO_CUDA_FP16": "1",
            "AUDIO_CUDA_FP16_CACHE": "/vol/models_fp16",
            "AUDIO_CUDA_TRT": "0",
            "AUDIO_CUDA_TRT_CACHE": "/vol/trt_cache_l4",
            "AUDIO_CUDA_TRT_REQUIRE_CACHE": "1",
            "AUDIO_CUDA_KEEP_MODELS": "0",
            "AUDIO_CUDA_MDX_BATCH": "8",
            "AUDIO_CUDA_MDX_BATCH_512": "4",
            "AUDIO_CUDA_NOVASR_BATCH": "4",
            "AUDIO_FLAC_COMPRESSION_LEVEL": "0",
            "MODAL_PARALLEL_MIN_SEC": "480",
            "MODAL_PARALLEL_MAX_CHUNKS": "8",
        })
        .add_local_dir(
            str(_CORE_DIR),
            remote_path="/app/core",
            ignore=["__pycache__", "*.pyc"],
        )
    )
    models_volume = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)
    app = modal.App(APP_NAME)

    @app.function(
        image=gpu_image,
        gpu=GPU_TYPE,
        cpu=4.0,
        memory=12288,
        volumes={VOLUME_MOUNT_PATH: models_volume},
        timeout=1800,
    )
    def prebuild_trt_engines() -> dict[str, Any]:
        import gc
        import numpy as np
        import onnxruntime as ort

        for p in ("/app", "/app/core"):
            if p not in sys.path:
                sys.path.insert(0, p)
        os.environ["AUDIO_CUDA_TRT"] = "1"
        os.environ["AUDIO_CUDA_TRT_REQUIRE_CACHE"] = "0"
        try:
            models_volume.reload()
        except Exception:
            pass
        _ensure_models_symlink()
        import ai_ort

        summary: dict[str, Any] = {}
        trt_root = Path(os.environ.get("AUDIO_CUDA_TRT_CACHE", "/vol/trt_cache_l4"))
        for name, dim_t in (
            ("Kim_Vocal_2.onnx", 256),
            ("UVR-MDX-NET-Voc_FT.onnx", 256),
            ("Reverb_HQ_By_FoxJoy.onnx", 512),
        ):
            m_path = Path(MODELS_MOUNT_PATH) / name
            if not m_path.is_file():
                continue
            t0 = time.monotonic()
            opts = ort.SessionOptions()
            sess = ai_ort.create_ort_session(m_path, opts)
            provs = list(sess.get_providers() or [])
            in_name = sess.get_inputs()[0].name
            out_name = sess.get_outputs()[0].name
            dummy = np.zeros((1, 4, 3072, dim_t), dtype=np.float32)
            sess.run([out_name], {in_name: dummy})
            del sess
            gc.collect()
            cdir = trt_root / m_path.stem
            engines = [e.name for e in cdir.glob("*.engine")] if cdir.is_dir() else []
            summary[name] = {"providers": provs, "sec": round(time.monotonic() - t0, 2), "engines": engines}
        models_volume.commit()
        return summary

    @app.function(
        image=gpu_image,
        gpu=GPU_TYPE,
        cpu=4.0,
        memory=12288,
        volumes={VOLUME_MOUNT_PATH: models_volume},
        secrets=[modal.Secret.from_name(SECRET_NAME)],
        scaledown_window=SCALEDOWN_WINDOW,
        min_containers=0,
        max_containers=8,
        timeout=TIMEOUT_SECONDS,
    )
    def process_chunk_worker(
        job_id: str,
        chunk_idx: int,
        in_rel: str,
        out_rel: str,
        chunk_opts: dict[str, Any],
        slice_start: float = 0.0,
        slice_dur: float = 0.0,
    ) -> tuple[int, str, list[str], str, int]:
        for p in ("/app", "/app/core"):
            if p not in sys.path:
                sys.path.insert(0, p)
        try:
            models_volume.reload()
        except Exception:
            pass
        _ensure_models_symlink()
        in_p = Path(VOLUME_MOUNT_PATH) / in_rel
        out_p = Path(VOLUME_MOUNT_PATH) / out_rel
        with tempfile.TemporaryDirectory(prefix=f"chunk_{chunk_idx}_") as td:
            tmp_dir = Path(td)
            if float(slice_dur) > 0.0:
                ffmpeg_exe = shutil.which("ffmpeg") or "ffmpeg"
                local_in = tmp_dir / f"in_{chunk_idx}.wav"
                seek_pre = max(0.0, float(slice_start) - 5.0)
                seek_post = float(slice_start) - seek_pre
                subprocess.run(
                    [
                        ffmpeg_exe, "-hide_banner", "-nostdin", "-y", "-v", "error",
                        "-ss", f"{seek_pre:.3f}", "-i", str(in_p),
                        "-ss", f"{seek_post:.3f}", "-t", f"{float(slice_dur):.3f}",
                        "-map", "0:a:0", "-vn", "-c:a", "pcm_s24le", str(local_in),
                    ],
                    check=True,
                    capture_output=True,
                )
            else:
                local_in = in_p
            dest, notes, _ = execute_upsample_job(
                local_in, tmp_dir / "out", chunk_opts, compute_sha256=False, include_notes=False
            )
            out_p.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(dest, out_p)
        stats = _query_gpu_stats()
        peak_u = stats[0] if stats is not None else 0
        models_volume.commit()
        return chunk_idx, out_rel, notes, _detect_gpu_name(), peak_u

    @app.function(
        image=cpu_image,
        cpu=4.0,
        memory=8192,
        volumes={VOLUME_MOUNT_PATH: models_volume},
        secrets=[modal.Secret.from_name(SECRET_NAME)],
        scaledown_window=5,
        min_containers=0,
        max_containers=1,
        timeout=TIMEOUT_SECONDS,
    )
    @modal.concurrent(max_inputs=8)
    @modal.asgi_app()
    def fastapi_app() -> Any:
        for p in ("/app", "/app/core"):
            if p not in sys.path:
                sys.path.insert(0, p)
        try:
            models_volume.reload()
        except Exception:
            pass
        _ensure_models_symlink()
        return build_fastapi_app()
