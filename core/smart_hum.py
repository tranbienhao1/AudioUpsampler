"""50 Hz / 60 Hz mains electrical hum detector (Goertzel) and surgical notch filter builder."""

from __future__ import annotations

import math
import os
from pathlib import Path
import shutil
import struct
import subprocess
from typing import Any

_SUBPROCESS_FLAGS = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0


def _goertzel_db(samples: tuple[float, ...], sr: int, freq_hz: float) -> float:
    n = len(samples)
    if n <= 0:
        return -120.0
    k = int(0.5 + (n * freq_hz) / float(sr))
    omega = (2.0 * math.pi * k) / float(n)
    coeff = 2.0 * math.cos(omega)
    q1 = 0.0
    q2 = 0.0
    for x in samples:
        q0 = coeff * q1 - q2 + x
        q2 = q1
        q1 = q0
    power = (q1 * q1) + (q2 * q2) - (q1 * q2 * coeff)
    norm_power = max(1e-18, power / float(n * n))
    return 10.0 * math.log10(norm_power)


def detect_mains_hum(
    path: Path,
    ffmpeg: str | None = None,
    max_sec: float = 20.0,
) -> dict[str, Any]:
    """Detect narrowband 50 Hz or 60 Hz mains hum relative to neighboring frequencies."""
    ff = ffmpeg or shutil.which("ffmpeg")
    if not ff:
        raise RuntimeError("Không tìm thấy FFmpeg.")
    src = Path(path).expanduser().resolve()
    if not src.is_file():
        raise FileNotFoundError(src)

    sr = 4000
    cmd = [
        ff, "-hide_banner", "-nostdin", "-v", "error",
        "-i", str(src),
        "-ac", "1", "-ar", str(sr),
        "-t", f"{max(1.0, float(max_sec)):.2f}",
        "-f", "f32le", "pipe:1",
    ]
    res = subprocess.run(cmd, capture_output=True, creationflags=_SUBPROCESS_FLAGS)
    raw = res.stdout or b""
    n = len(raw) // 4
    if n < 200:
        return {"has_hum": False, "hum_hz": 0, "prominence_db": 0.0, "harmonics": []}

    samples = struct.unpack(f"<{n}f", raw[: n * 4])
    if max(abs(x) for x in samples) < 1e-4:
        return {"has_hum": False, "hum_hz": 0, "prominence_db": 0.0, "harmonics": []}

    p43 = _goertzel_db(samples, sr, 43.0)
    p50 = _goertzel_db(samples, sr, 50.0)
    p55 = _goertzel_db(samples, sr, 55.0)
    p60 = _goertzel_db(samples, sr, 60.0)
    p67 = _goertzel_db(samples, sr, 67.0)

    prom_50 = p50 - 0.5 * (p43 + p55)
    prom_60 = p60 - 0.5 * (p55 + p67)

    if prom_50 >= prom_60:
        hum_hz = 50
        max_prom = prom_50
    else:
        hum_hz = 60
        max_prom = prom_60

    has_hum = max_prom >= 12.0
    harmonics = [hum_hz, hum_hz * 2, hum_hz * 3] if has_hum else []
    return {
        "has_hum": has_hum,
        "hum_hz": hum_hz if has_hum else 0,
        "prominence_db": round(max_prom, 2),
        "harmonics": harmonics,
    }


def build_hum_notch_filters(hum_info: dict[str, Any]) -> list[str]:
    """Build narrow high-Q notch filters for fundamental + 2nd/3rd harmonics of mains hum."""
    if not hum_info.get("has_hum") or not hum_info.get("hum_hz"):
        return []
    harmonics = hum_info.get("harmonics") or [int(hum_info["hum_hz"])]
    return [f"equalizer=f={int(hz)}:t=q:w=30:g=-18" for hz in harmonics[:3]]
