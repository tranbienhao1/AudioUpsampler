"""Local hardware speed benchmark & configuration advisor."""

from __future__ import annotations

import math
import os
from pathlib import Path
import shutil
import struct
import subprocess
import tempfile
import time
from typing import Any
import wave

import smart_system

_SUBPROCESS_FLAGS = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0


def _write_bench_wav(path: Path, duration_sec: float = 2.0, sr: int = 44100) -> None:
    n_frames = int(sr * duration_sec)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        frames = bytearray()
        for i in range(n_frames):
            val = int(14000 * math.sin(2.0 * math.pi * 440.0 * (i / sr)))
            frames += struct.pack("<hh", val, val)
        wf.writeframes(bytes(frames))


def run_local_benchmark(*, include_ai: bool = True) -> dict[str, Any]:
    """Measure FFmpeg resample/FLAC speed, CPU/RAM/GPU capabilities, and recommend settings."""
    ff = shutil.which("ffmpeg")
    if not ff:
        raise RuntimeError("Không tìm thấy FFmpeg để chạy Benchmark.")

    cpu_cores = int(os.cpu_count() or 4)
    avail_ram_gb = smart_system.get_available_ram_gb()

    providers: list[str] = []
    has_gpu = False
    if include_ai:
        try:
            import ai_ort

            providers = list(ai_ort.get_ort_providers())
            has_gpu = bool(ai_ort.has_gpu_provider(providers))
        except Exception:
            providers = []
            has_gpu = False

    with tempfile.TemporaryDirectory(prefix="bench_") as tmp:
        tmp_dir = Path(tmp)
        wav_p = tmp_dir / "bench_in.wav"
        flac_p = tmp_dir / "bench_out.flac"
        _write_bench_wav(wav_p, duration_sec=2.0, sr=44100)

        t0 = time.monotonic()
        res = subprocess.run(
            [
                ff, "-hide_banner", "-nostdin", "-y", "-v", "error",
                "-i", str(wav_p),
                "-af", "aresample=96000",
                "-c:a", "flac", "-compression_level", "1", "-sample_fmt", "s16",
                str(flac_p),
            ],
            capture_output=True,
            text=True,
            creationflags=_SUBPROCESS_FLAGS,
        )
        elapsed_s = max(0.001, time.monotonic() - t0)
        if res.returncode != 0 or not flac_p.is_file():
            raise RuntimeError(f"Benchmark FFmpeg lỗi: {(res.stderr or '').strip()}")

    ffmpeg_xrt = 2.0 / elapsed_s
    if avail_ram_gb is not None and avail_ram_gb < 3.0:
        rec_workers = 1
    elif cpu_cores >= 8 and (avail_ram_gb is None or avail_ram_gb >= 6.0):
        rec_workers = 3 if ffmpeg_xrt >= 15.0 else 2
    else:
        rec_workers = 2 if cpu_cores >= 4 else 1

    if has_gpu and (avail_ram_gb is None or avail_ram_gb >= 8.0):
        rec_preset = "master_studio"
    elif has_gpu or ffmpeg_xrt >= 12.0:
        rec_preset = "yt_single"
    else:
        rec_preset = "mp3_restore"

    ram_str = f"{avail_ram_gb:.1f} GiB" if avail_ram_gb is not None else "N/A"
    gpu_str = ", ".join(providers) if providers else ("Bỏ qua" if not include_ai else "CPU Only")
    report = "\n".join([
        "Kết quả Benchmark hiệu năng máy:",
        f"- Tốc độ FFmpeg (44.1kHz -> 96kHz FLAC): {ffmpeg_xrt:.1f}x thời gian thực ({elapsed_s:.2f}s cho 2s audio)",
        f"- CPU: {cpu_cores} luồng | RAM trống: {ram_str}",
        f"- AI Providers: {gpu_str}",
        f"- Gợi ý luồng batch (Workers): {rec_workers}",
        f"- Gợi ý Preset tối ưu: {rec_preset}",
    ])

    return {
        "ffmpeg_xrt": round(ffmpeg_xrt, 2),
        "elapsed_s": round(elapsed_s, 3),
        "cpu_cores": cpu_cores,
        "avail_ram_gb": None if avail_ram_gb is None else round(avail_ram_gb, 2),
        "has_gpu": has_gpu,
        "providers": providers,
        "recommended_workers": rec_workers,
        "recommended_preset": rec_preset,
        "report": report,
    }
