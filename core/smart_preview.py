"""Peak-energy highlight preview clip extractor (_previews/)."""

from __future__ import annotations

import math
import os
from pathlib import Path
import shutil
import struct
import subprocess

_SUBPROCESS_FLAGS = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0


def find_highlight_window(
    path: Path,
    *,
    clip_sec: float = 30.0,
    ffmpeg: str | None = None,
    duration_sec: float | None = None,
) -> tuple[float, float]:
    """Locate the highest-energy window of length clip_sec avoiding intro/outro edges."""
    src = Path(path).expanduser().resolve()
    if not src.is_file():
        raise FileNotFoundError(src)

    dur = float(duration_sec or 0.0)
    if dur <= 0.0:
        try:
            from audio_metrics import inspect_audio

            dur = float(inspect_audio(src).get("duration") or 0.0)
        except Exception:
            dur = 0.0

    want = max(1.0, float(clip_sec))
    if dur > 0.0 and dur <= want:
        return (0.0, dur)

    ff = ffmpeg or shutil.which("ffmpeg")
    if not ff:
        return (0.0, min(want, dur) if dur > 0.0 else want)

    sr = 8000
    cmd = [
        ff, "-hide_banner", "-nostdin", "-v", "error",
        "-i", str(src),
        "-ac", "1", "-ar", str(sr),
        "-f", "f32le", "pipe:1",
    ]
    res = subprocess.run(cmd, capture_output=True, creationflags=_SUBPROCESS_FLAGS)
    raw = res.stdout or b""
    n_samples = len(raw) // 4
    if n_samples <= 0:
        return (0.0, min(want, dur) if dur > 0.0 else want)

    samples = struct.unpack(f"<{n_samples}f", raw[: n_samples * 4])
    actual_dur = n_samples / float(sr)
    if actual_dur <= want:
        return (0.0, actual_dur)

    sec_rms: list[float] = []
    for s_idx in range(0, n_samples, sr):
        chunk = samples[s_idx : s_idx + sr]
        if not chunk:
            break
        mean_sq = sum(x * x for x in chunk) / float(len(chunk))
        sec_rms.append(math.sqrt(mean_sq))

    n_secs = len(sec_rms)
    win = max(1, min(n_secs, int(round(want))))
    if n_secs <= win:
        return (0.0, actual_dur)

    lo = int(0.15 * n_secs)
    hi = max(lo, int(0.85 * n_secs) - win)
    if hi < lo:
        lo, hi = 0, n_secs - win

    best_start = lo
    best_energy = -1.0
    for start in range(lo, hi + 1):
        energy = sum(sec_rms[start : start + win]) / float(win)
        if energy > best_energy:
            best_energy = energy
            best_start = start

    out_dur = min(want, actual_dur - float(best_start))
    return (float(best_start), float(max(0.5, out_dur)))


def export_preview_clip(
    source: Path,
    output_dir: Path | None = None,
    *,
    clip_sec: float = 30.0,
    fmt: str = "mp3",
    ffmpeg: str | None = None,
) -> Path:
    """Export a smooth fade-in/out highlight preview clip into _previews/ or output_dir."""
    ff = ffmpeg or shutil.which("ffmpeg")
    if not ff:
        raise RuntimeError("Không tìm thấy FFmpeg.")
    src = Path(source).expanduser().resolve()
    if not src.is_file():
        raise FileNotFoundError(src)

    out_dir = Path(output_dir).expanduser().resolve() if output_dir is not None else (src.parent / "_previews")
    out_dir.mkdir(parents=True, exist_ok=True)

    fmt_low = (fmt or "mp3").strip().lower()
    if fmt_low not in ("mp3", "m4a", "flac"):
        fmt_low = "mp3"

    start_sec, dur_sec = find_highlight_window(src, clip_sec=clip_sec, ffmpeg=ff)
    dest = out_dir / f"{src.stem}_preview{int(round(clip_sec))}s.{fmt_low}"
    fade_d = min(1.5, dur_sec * 0.15)
    fade_out_st = max(0.0, dur_sec - fade_d)
    af = f"afade=t=in:st=0:d={fade_d:.3f}:curve=qsin,afade=t=out:st={fade_out_st:.3f}:d={fade_d:.3f}:curve=qsin"

    cmd = [
        ff, "-hide_banner", "-nostdin", "-y", "-v", "error",
        "-ss", f"{start_sec:.3f}",
        "-t", f"{dur_sec:.3f}",
        "-i", str(src),
        "-vn",
        "-af", af,
    ]
    if fmt_low == "mp3":
        cmd += ["-c:a", "libmp3lame", "-b:a", "192k"]
    elif fmt_low == "m4a":
        cmd += ["-c:a", "aac", "-b:a", "192k"]
    else:
        cmd += ["-c:a", "flac", "-compression_level", "1"]
    cmd.append(str(dest))

    res = subprocess.run(cmd, capture_output=True, text=True, creationflags=_SUBPROCESS_FLAGS)
    if res.returncode != 0 or not dest.is_file() or dest.stat().st_size == 0:
        raise RuntimeError(f"Xuất preview thất bại: {(res.stderr or '').strip()}")
    return dest
