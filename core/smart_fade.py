"""Edge click/pop detector and anti-pop micro-fade filter builder."""

from __future__ import annotations

import os
from pathlib import Path
import shutil
import struct
import subprocess
from typing import Any

_SUBPROCESS_FLAGS = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0


def detect_edge_clicks(
    path: Path,
    ffmpeg: str | None = None,
    threshold: float = 0.15,
) -> dict[str, Any]:
    """Measure peak amplitude in the first 10ms and last 10ms to detect non-zero edge clicks."""
    ff = ffmpeg or shutil.which("ffmpeg")
    if not ff:
        raise RuntimeError("Không tìm thấy FFmpeg.")
    src = Path(path).expanduser().resolve()
    if not src.is_file():
        raise FileNotFoundError(src)

    sr = 16000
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
        return {
            "start_click": False,
            "end_click": False,
            "start_peak": 0.0,
            "end_peak": 0.0,
            "duration_sec": 0.0,
        }

    samples = struct.unpack(f"<{n_samples}f", raw[: n_samples * 4])
    win = max(1, min(n_samples, int(sr * 0.010)))
    start_peak = max(abs(x) for x in samples[:win])
    end_peak = max(abs(x) for x in samples[-win:])
    thr = float(threshold)

    return {
        "start_click": start_peak >= thr,
        "end_click": end_peak >= thr,
        "start_peak": round(start_peak, 4),
        "end_peak": round(end_peak, 4),
        "duration_sec": round(n_samples / float(sr), 3),
    }


def build_smart_fade_filters(
    duration_sec: float,
    *,
    fade_in_sec: float = 0.015,
    fade_out_sec: float = 0.030,
    only_if_needed: bool = False,
    edge_info: dict[str, Any] | None = None,
) -> list[str]:
    """Build smooth quarter-sine micro-fade FFmpeg filters to prevent start/end pops."""
    dur = float(duration_sec or 0.0)
    if dur <= 0.1:
        return []

    need_in = True
    need_out = True
    if only_if_needed and edge_info is not None:
        need_in = bool(edge_info.get("start_click"))
        need_out = bool(edge_info.get("end_click"))

    filters: list[str] = []
    fi = min(max(0.002, float(fade_in_sec)), dur * 0.25)
    fo = min(max(0.002, float(fade_out_sec)), dur * 0.25)

    if need_in:
        filters.append(f"afade=t=in:st=0:d={fi:.3f}:curve=qsin")
    if need_out:
        st_out = max(0.0, dur - fo)
        filters.append(f"afade=t=out:st={st_out:.3f}:d={fo:.3f}:curve=qsin")
    return filters
