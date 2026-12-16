"""One-click environment, FFmpeg, yt-dlp, WinRAR, ONNX GPU, RAM, and disk diagnostics."""

from __future__ import annotations

import os
from pathlib import Path
import shutil
import subprocess
import sys
from typing import Any

_SUBPROCESS_FLAGS = getattr(subprocess, "CREATE_NO_WINDOW", 0) if os.name == "nt" else 0


def _probe_version(cmd: list[str]) -> str:
    try:
        res = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=5,
            creationflags=_SUBPROCESS_FLAGS,
        )
        out = (res.stdout or res.stderr or "").strip().splitlines()
        return out[0].strip() if out else ""
    except Exception:
        return ""


def run_system_diagnostics(output_dir: Path | None = None) -> dict[str, Any]:
    """Inspect external binaries, ONNX Runtime GPU providers, models, RAM, and disk space."""
    checks: list[dict[str, Any]] = []

    ffmpeg = shutil.which("ffmpeg")
    ffprobe = shutil.which("ffprobe")
    ffmpeg_ver = _probe_version([ffmpeg, "-version"]) if ffmpeg else ""
    checks.append({
        "name": "FFmpeg",
        "ok": bool(ffmpeg and ffprobe),
        "required": True,
        "detail": ffmpeg_ver or ("Thiếu ffmpeg/ffprobe trong PATH" if not (ffmpeg and ffprobe) else "OK"),
    })

    flac_bin = shutil.which("flac")
    flac_ver = _probe_version([flac_bin, "--version"]) if flac_bin else ""
    checks.append({
        "name": "FLAC CLI",
        "ok": bool(flac_bin),
        "required": False,
        "detail": flac_ver or "Chưa cài (dùng FFmpeg verify dự phòng)",
    })

    ytdlp = shutil.which("yt-dlp")
    yt_ver = _probe_version([ytdlp, "--version"]) if ytdlp else ""
    checks.append({
        "name": "yt-dlp",
        "ok": bool(ytdlp),
        "required": False,
        "detail": f"yt-dlp {yt_ver}" if yt_ver else "Chưa cài trong PATH",
    })

    rar_exe: str | None = None
    try:
        import lrc_packager

        rar_exe = lrc_packager.find_rar_exe()
    except Exception:
        rar_exe = None
    checks.append({
        "name": "WinRAR (Rar.exe)",
        "ok": bool(rar_exe),
        "required": False,
        "detail": rar_exe or "Không có (tự fallback sang .ZIP)",
    })

    ort_detail = "CPU"
    ort_ok = False
    try:
        import ai_ort

        provs = ai_ort.get_ort_providers()
        ort_detail = ai_ort.describe_accel(provs)
        ort_ok = True
    except Exception as exc:
        ort_detail = f"Lỗi ONNX Runtime: {exc}"
    models_dir = Path(__file__).resolve().parent.parent / "models"
    onnx_count = len(list(models_dir.glob("*.onnx"))) if models_dir.is_dir() else 0
    checks.append({
        "name": "AI Engine & Models",
        "ok": ort_ok,
        "required": False,
        "detail": f"{ort_detail} | {onnx_count} mô hình .onnx trong models/",
    })

    ram_detail = "N/A"
    ram_ok = True
    try:
        import smart_system

        avail_ram = smart_system.get_available_ram_gb()
        if avail_ram is not None:
            ram_detail = f"{avail_ram:.2f} GiB khả dụng"
            ram_ok = avail_ram >= 2.0
    except Exception:
        pass
    checks.append({
        "name": "RAM",
        "ok": ram_ok,
        "required": False,
        "detail": ram_detail,
    })

    disk_target = Path(output_dir).expanduser().resolve() if output_dir is not None else Path.cwd()
    disk_ok, free_mb = True, 0.0
    try:
        import smart_system

        disk_ok, free_mb = smart_system.check_disk_space_mb(disk_target, required_mb=500.0)
        disk_detail = f"Còn {free_mb:.0f} MB ({free_mb / 1024.0:.1f} GB) tại {disk_target}"
    except Exception as exc:
        disk_detail = f"Không kiểm tra được: {exc}"
    checks.append({
        "name": "Ổ đĩa đích",
        "ok": disk_ok,
        "required": False,
        "detail": disk_detail,
    })

    overall_ok = all(c["ok"] for c in checks if c["required"])
    lines = [
        f"=== Chẩn đoán hệ thống Audio Upsampler ({sys.version.split()[0]}) ===",
        *(f"[{'PASS' if c['ok'] else ('FAIL' if c['required'] else 'WARN')}] {c['name']}: {c['detail']}" for c in checks),
    ]
    return {"ok": overall_ok, "checks": checks, "report": "\n".join(lines)}
