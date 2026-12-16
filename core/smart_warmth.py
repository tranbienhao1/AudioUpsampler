"""Digital harshness (3-7.5 kHz) detector and analog warmth EQ / soft-clip polisher."""

from __future__ import annotations

import math
import os
from pathlib import Path
import shutil
import struct
import subprocess
from typing import Any

_SUBPROCESS_FLAGS = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0


def _decode_rms(ff: str, src: Path, max_sec: float, af: str | None = None) -> float:
    cmd = [ff, "-hide_banner", "-nostdin", "-v", "error", "-i", str(src)]
    if af:
        cmd += ["-af", af]
    cmd += ["-ac", "1", "-ar", "24000", "-t", f"{max(1.0, float(max_sec)):.2f}", "-f", "f32le", "pipe:1"]
    res = subprocess.run(cmd, capture_output=True, creationflags=_SUBPROCESS_FLAGS)
    raw = res.stdout or b""
    n = len(raw) // 4
    if n <= 0:
        return 0.0
    samples = struct.unpack(f"<{n}f", raw[: n * 4])
    return math.sqrt(sum(x * x for x in samples) / float(n))


def detect_digital_harshness(
    path: Path,
    ffmpeg: str | None = None,
    max_sec: float = 30.0,
) -> dict[str, Any]:
    """Compare 3-7.5 kHz energy against fullband RMS to detect digital harshness."""
    ff = ffmpeg or shutil.which("ffmpeg")
    if not ff:
        raise RuntimeError("Không tìm thấy FFmpeg.")
    src = Path(path).expanduser().resolve()
    if not src.is_file():
        raise FileNotFoundError(src)

    rms_full = _decode_rms(ff, src, max_sec, af=None)
    if rms_full < 1e-5:
        return {"harsh_ratio_db": -99.0, "is_harsh": False, "suggested_cut_db": 0.0}

    rms_harsh = _decode_rms(ff, src, max_sec, af="bandpass=f=4800:width_type=h:w=4000")
    ratio_db = 20.0 * math.log10((rms_harsh + 1e-9) / (rms_full + 1e-9))
    is_harsh = ratio_db > -6.5
    cut_db = round(min(3.5, max(0.0, (ratio_db + 6.5) * 0.6)), 2) if is_harsh else 0.0
    return {
        "harsh_ratio_db": round(ratio_db, 2),
        "is_harsh": is_harsh,
        "suggested_cut_db": cut_db,
    }


def build_warmth_filters(*, strength: str = "subtle", harsh_cut_db: float = 0.0) -> list[str]:
    """Build gentle analog warmth EQ + optional tanh soft-clipping filters."""
    mode = (strength or "subtle").strip().lower()
    if mode == "warm":
        filters = [
            "equalizer=f=160:t=q:w=0.8:g=1.4",
            "equalizer=f=3600:t=q:w=1.1:g=-1.4",
            "treble=g=-0.8:f=12000",
        ]
    elif mode == "tape":
        filters = [
            "equalizer=f=140:t=q:w=0.8:g=1.6",
            "equalizer=f=4200:t=q:w=1.2:g=-1.2",
            "asoftclip=type=tanh:threshold=0.92",
        ]
    else:
        filters = [
            "equalizer=f=180:t=q:w=0.9:g=0.8",
            "equalizer=f=3800:t=q:w=1.2:g=-0.8",
        ]

    cut = float(harsh_cut_db or 0.0)
    if cut > 0.3:
        filters.append(f"equalizer=f=4500:t=q:w=1.4:g=-{min(4.0, cut):.2f}")
    return filters
