"""Simultaneous portable companion copy transcoder (M4A 256k / Opus 192k / MP3 320k)."""

from __future__ import annotations

import os
from pathlib import Path
import shutil
import subprocess

_SUBPROCESS_FLAGS = getattr(subprocess, "CREATE_NO_WINDOW", 0) if os.name == "nt" else 0

COMPANION_FORMATS: dict[str, tuple[str, str]] = {
    "m4a": ("M4A 256k", ".m4a"),
    "opus": ("Opus 192k", ".opus"),
    "mp3": ("MP3 320k", ".mp3"),
}


def transcode_companion_copy(
    master_path: Path,
    fmt: str,
    *,
    ffmpeg: str | None = None,
    overwrite: bool = False,
) -> Path | None:
    """Transcode a fast portable companion copy into Portable_<FMT>/ alongside the master file."""
    fmt_key = (fmt or "").strip().lower()
    if fmt_key not in COMPANION_FORMATS:
        raise ValueError(f"Định dạng bản phụ không hỗ trợ: {fmt}")

    src = Path(master_path).expanduser().resolve()
    if not src.is_file():
        raise FileNotFoundError(src)

    ffmpeg_exe = ffmpeg or shutil.which("ffmpeg")
    if not ffmpeg_exe:
        raise RuntimeError("Không tìm thấy FFmpeg để xuất bản phụ.")

    _, ext = COMPANION_FORMATS[fmt_key]
    out_dir = src.parent / f"Portable_{fmt_key.upper()}"
    out_dir.mkdir(parents=True, exist_ok=True)
    dest = out_dir / f"{src.stem}{ext}"
    if dest.exists() and not overwrite and dest.stat().st_size > 0:
        return dest

    stage = out_dir / f"{src.stem}.part{ext}"
    stage.unlink(missing_ok=True)

    cmd = [
        ffmpeg_exe,
        "-hide_banner",
        "-nostdin",
        "-y",
        "-v",
        "error",
        "-i",
        str(src),
        "-map",
        "0:a:0",
        "-map_metadata",
        "0",
    ]
    if fmt_key == "opus":
        cmd += ["-vn", "-ar", "48000", "-c:a", "libopus", "-b:a", "192k", "-vbr", "on", "-compression_level", "10"]
    elif fmt_key == "m4a":
        cmd += ["-map", "0:v:0?", "-c:v", "copy", "-disposition:v:0", "attached_pic", "-c:a", "aac", "-b:a", "256k"]
    else:
        cmd += [
            "-map",
            "0:v:0?",
            "-c:v",
            "copy",
            "-disposition:v:0",
            "attached_pic",
            "-c:a",
            "libmp3lame",
            "-b:a",
            "320k",
            "-id3v2_version",
            "3",
        ]
    cmd.append(str(stage))

    res = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        creationflags=_SUBPROCESS_FLAGS,
    )
    if res.returncode or not stage.is_file() or stage.stat().st_size == 0:
        stage.unlink(missing_ok=True)
        raise RuntimeError(res.stderr.strip() or f"Xuất bản phụ {fmt_key.upper()} thất bại")

    stage.replace(dest)
    return dest
