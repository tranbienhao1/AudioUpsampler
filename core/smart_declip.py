"""Hard clipping / flat-top detector & pre-AI adeclip restoration filter builder."""

from __future__ import annotations

import os
from pathlib import Path
import shutil
import struct
import subprocess
from typing import Any

_SUBPROCESS_FLAGS = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0


def detect_hard_clipping(
    path: Path,
    ffmpeg: str | None = None,
    max_sec: float = 45.0,
    clip_thresh: float = 0.992,
) -> dict[str, Any]:
    """Detect digital flat-top clipping runs in mono-folded PCM."""
    ff = ffmpeg or shutil.which("ffmpeg")
    if not ff:
        raise RuntimeError("Không tìm thấy FFmpeg.")
    src = Path(path).expanduser().resolve()
    if not src.is_file():
        raise FileNotFoundError(src)

    cmd = [
        ff, "-hide_banner", "-nostdin", "-v", "error",
        "-i", str(src),
        "-ac", "1", "-ar", "16000",
        "-t", f"{max(1.0, float(max_sec)):.2f}",
        "-f", "f32le", "pipe:1",
    ]
    res = subprocess.run(cmd, capture_output=True, creationflags=_SUBPROCESS_FLAGS)
    raw = res.stdout or b""
    n = len(raw) // 4
    if n <= 0:
        return {
            "clipped_samples": 0,
            "clipped_runs": 0,
            "clip_ratio": 0.0,
            "severity": "NONE",
            "needs_declip": False,
        }

    thr = float(clip_thresh)
    try:
        import numpy as np

        arr = np.frombuffer(raw[: n * 4], dtype="<f4")
        mask = np.abs(arr) >= thr
        clipped_samples = int(np.count_nonzero(mask))
        if clipped_samples >= 3:
            m_int = mask.astype(np.int8)
            padded = np.concatenate(([0], m_int, [0]))
            diffs = np.diff(padded)
            starts = np.flatnonzero(diffs == 1)
            ends = np.flatnonzero(diffs == -1)
            clipped_runs = int(np.count_nonzero((ends - starts) >= 3))
        else:
            clipped_runs = 0
    except ImportError:
        samples = struct.unpack(f"<{n}f", raw[: n * 4])
        clipped_samples = 0
        clipped_runs = 0
        run_len = 0

        for s in samples:
            if abs(s) >= thr:
                clipped_samples += 1
                run_len += 1
            else:
                if run_len >= 3:
                    clipped_runs += 1
                run_len = 0
        if run_len >= 3:
            clipped_runs += 1

    clip_ratio = clipped_samples / float(n)
    if clipped_runs >= 10 or clip_ratio >= 0.002:
        severity = "HEAVY"
    elif clipped_runs >= 2 or clip_ratio >= 0.0003:
        severity = "MILD"
    else:
        severity = "NONE"

    return {
        "clipped_samples": clipped_samples,
        "clipped_runs": clipped_runs,
        "clip_ratio": round(clip_ratio, 6),
        "severity": severity,
        "needs_declip": severity != "NONE",
    }


def build_declip_filters(clip_info: dict[str, Any]) -> list[str]:
    """Build headroom + FFmpeg adeclip filters when clipping is detected."""
    if not clip_info.get("needs_declip"):
        return []
    return ["volume=-2.5dB", "adeclip"]
