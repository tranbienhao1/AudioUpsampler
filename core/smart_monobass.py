"""Sub-bass mono compatibility checker and phase-collapse guard (< 120 Hz)."""

from __future__ import annotations

import math
import os
from pathlib import Path
import shutil
import struct
import subprocess
from typing import Any

_SUBPROCESS_FLAGS = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0


def analyze_bass_mono_compat(
    path: Path,
    ffmpeg: str | None = None,
    cutoff_hz: float = 120.0,
    max_sec: float = 35.0,
) -> dict[str, Any]:
    """Measure sub-bass L/R correlation and mono-fold energy loss below cutoff_hz."""
    ff = ffmpeg or shutil.which("ffmpeg")
    if not ff:
        raise RuntimeError("Không tìm thấy FFmpeg.")
    src = Path(path).expanduser().resolve()
    if not src.is_file():
        raise FileNotFoundError(src)

    cut = max(40.0, min(300.0, float(cutoff_hz)))
    cmd = [
        ff, "-hide_banner", "-nostdin", "-v", "error",
        "-i", str(src),
        "-af", f"lowpass=f={cut:.1f}:poles=2",
        "-ac", "2", "-ar", "8000",
        "-t", f"{max(1.0, float(max_sec)):.2f}",
        "-f", "f32le", "pipe:1",
    ]
    res = subprocess.run(cmd, capture_output=True, creationflags=_SUBPROCESS_FLAGS)
    raw = res.stdout or b""
    n_pairs = len(raw) // 8
    if n_pairs <= 0:
        return {
            "path": str(src),
            "name": src.name,
            "cutoff_hz": cut,
            "low_corr": 1.0,
            "mono_loss_db": 0.0,
            "verdict": "SAFE",
            "needs_mono_bass": False,
        }

    vals = struct.unpack(f"<{n_pairs * 2}f", raw[: n_pairs * 8])
    left = vals[0::2]
    right = vals[1::2]

    sum_l2 = 0.0
    sum_r2 = 0.0
    sum_lr = 0.0
    sum_m2 = 0.0
    for l_s, r_s in zip(left, right):
        sum_l2 += l_s * l_s
        sum_r2 += r_s * r_s
        sum_lr += l_s * r_s
        m_s = 0.5 * (l_s + r_s)
        sum_m2 += m_s * m_s

    rms_stereo = math.sqrt((sum_l2 + sum_r2) / float(2 * n_pairs))
    if rms_stereo < 1e-4:
        return {
            "path": str(src),
            "name": src.name,
            "cutoff_hz": cut,
            "low_corr": 1.0,
            "mono_loss_db": 0.0,
            "verdict": "SAFE",
            "needs_mono_bass": False,
        }

    rms_mono = math.sqrt(sum_m2 / float(n_pairs))
    low_corr = sum_lr / (math.sqrt(sum_l2 * sum_r2) + 1e-12)
    mono_loss_db = 20.0 * math.log10((rms_mono + 1e-9) / (rms_stereo + 1e-9))

    if low_corr < 0.2 or mono_loss_db < -3.0:
        verdict = "COLLAPSE"
    elif low_corr < 0.6 or mono_loss_db < -1.5:
        verdict = "WARN"
    else:
        verdict = "SAFE"

    return {
        "path": str(src),
        "name": src.name,
        "cutoff_hz": cut,
        "low_corr": round(low_corr, 4),
        "mono_loss_db": round(mono_loss_db, 2),
        "verdict": verdict,
        "needs_mono_bass": verdict != "SAFE",
    }


def build_mono_bass_graph(cutoff_hz: float = 120.0) -> str:
    """Return an acrossover filtergraph string collapsing < cutoff_hz to mono."""
    cut = max(40.0, min(300.0, float(cutoff_hz)))
    return (
        f"acrossover=split={cut:.0f}:order=4th[mb_lo][mb_hi];"
        "[mb_lo]pan=stereo|c0=0.5*c0+0.5*c1|c1=0.5*c0+0.5*c1[mb_lom];"
        "[mb_lom][mb_hi]amix=inputs=2:normalize=0:duration=first"
    )


def build_linear_mono_guard_filter(compat_info: dict[str, Any]) -> list[str]:
    """Return linear-chain stereotools side-tightening filter based on compat verdict."""
    verdict = str(compat_info.get("verdict") or "SAFE").upper()
    if verdict == "COLLAPSE":
        return ["stereotools=mlev=1:slev=0.55"]
    if verdict == "WARN":
        return ["stereotools=mlev=1:slev=0.78"]
    return []
