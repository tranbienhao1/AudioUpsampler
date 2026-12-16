"""Before vs After stacked spectrogram PNG sheet exporter via FFmpeg showspectrumpic."""

from __future__ import annotations

import os
from pathlib import Path
import shutil
import subprocess

_SUBPROCESS_FLAGS = getattr(subprocess, "CREATE_NO_WINDOW", 0) if os.name == "nt" else 0


def render_before_after_spectrum_png(
    before_path: Path,
    after_path: Path,
    out_png: Path,
    *,
    width: int = 1280,
    height_each: int = 420,
    ffmpeg: str | None = None,
) -> Path:
    """Render a vertically stacked Before (top) vs After (bottom) spectrogram PNG comparison."""
    ffmpeg_exe = ffmpeg or shutil.which("ffmpeg")
    if not ffmpeg_exe:
        raise RuntimeError("Không tìm thấy FFmpeg để xuất ảnh phổ.")

    b_p = Path(before_path).expanduser().resolve()
    a_p = Path(after_path).expanduser().resolve()
    if not b_p.is_file():
        raise FileNotFoundError(b_p)
    if not a_p.is_file():
        raise FileNotFoundError(a_p)

    out_p = Path(out_png).expanduser().resolve()
    out_p.parent.mkdir(parents=True, exist_ok=True)

    fc = (
        f"[0:a:0]showspectrumpic=s={int(width)}x{int(height_each)}:color=fiery:scale=log:fscale=lin:legend=1,scale={int(width)}:-1:flags=lanczos[top];"
        f"[1:a:0]showspectrumpic=s={int(width)}x{int(height_each)}:color=fiery:scale=log:fscale=lin:legend=1,scale={int(width)}:-1:flags=lanczos[bot];"
        "[top][bot]vstack=inputs=2[outv]"
    )
    cmd = [
        ffmpeg_exe,
        "-hide_banner",
        "-nostdin",
        "-y",
        "-v",
        "error",
        "-i",
        str(b_p),
        "-i",
        str(a_p),
        "-filter_complex",
        fc,
        "-map",
        "[outv]",
        "-frames:v",
        "1",
        str(out_p),
    ]
    res = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        creationflags=_SUBPROCESS_FLAGS,
    )
    if res.returncode or not out_p.is_file() or out_p.stat().st_size <= 1024:
        raise RuntimeError(res.stderr.strip() or "Xuất ảnh phổ Trước/Sau PNG thất bại")
    return out_p
