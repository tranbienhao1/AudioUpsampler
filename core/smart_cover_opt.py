"""1:1 Square HD Cover Art optimizer using FFmpeg center-crop + Lanczos scale."""

from __future__ import annotations

import os
from pathlib import Path
import shutil
import subprocess

_SUBPROCESS_FLAGS = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
_COVER_EXTS = frozenset({".jpg", ".jpeg", ".png"})
_SKIP_DIRS = frozenset({"_quarantine", "_previews", "_originals_done"})


def optimize_cover_image(
    image_path: Path,
    out_path: Path | None = None,
    *,
    size: int = 1000,
    quality: int = 3,
    ffmpeg: str | None = None,
) -> Path:
    """Center-crop image_path to 1:1 square (capped at size px without upscaling) and save crisp JPEG."""
    ff = ffmpeg or shutil.which("ffmpeg")
    if not ff:
        raise RuntimeError("Không tìm thấy FFmpeg.")
    src = Path(image_path).expanduser().resolve()
    if not src.is_file():
        raise FileNotFoundError(src)

    dst = (
        Path(out_path).expanduser().resolve()
        if out_path is not None
        else src.with_name(f"{src.stem}_square.jpg")
    )
    dst.parent.mkdir(parents=True, exist_ok=True)
    in_place = dst == src
    write_target = dst.with_name(f"._cov_{dst.stem}.jpg") if in_place else dst

    sz = max(64, int(size))
    q_val = max(1, min(31, int(quality)))
    vf = f"crop='min(iw,ih)':'min(iw,ih)',scale='min(iw,{sz})':'min(ih,{sz})':flags=lanczos"

    cmd = [
        ff, "-hide_banner", "-nostdin", "-y", "-v", "error",
        "-i", str(src),
        "-vf", vf,
        "-frames:v", "1",
        "-q:v", str(q_val),
        str(write_target),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, creationflags=_SUBPROCESS_FLAGS)
    if res.returncode != 0 or not write_target.is_file() or write_target.stat().st_size == 0:
        if in_place:
            write_target.unlink(missing_ok=True)
        raise RuntimeError(f"Tối ưu ảnh bìa thất bại: {(res.stderr or '').strip()}")

    if in_place:
        write_target.replace(dst)
    return dst


def batch_optimize_covers(
    folder: Path,
    *,
    size: int = 1000,
    in_place: bool = False,
    ffmpeg: str | None = None,
) -> list[Path]:
    """Optimize all cover images inside folder recursively and return output Paths."""
    root = Path(folder).expanduser().resolve()
    if not root.is_dir():
        raise FileNotFoundError(root)

    outputs: list[Path] = []
    for p in sorted(root.rglob("*"), key=lambda x: str(x).lower()):
        if not p.is_file() or p.suffix.lower() not in _COVER_EXTS:
            continue
        low_name = p.name.lower()
        if low_name.endswith("_square.jpg") or low_name.endswith("_spectrum_qa.png"):
            continue
        rel_parts = p.relative_to(root).parts[:-1]
        if any(part.lower() in _SKIP_DIRS for part in rel_parts):
            continue
        out_p = optimize_cover_image(
            p,
            out_path=(p if in_place else None),
            size=size,
            ffmpeg=ffmpeg,
        )
        outputs.append(out_p)
    return outputs
