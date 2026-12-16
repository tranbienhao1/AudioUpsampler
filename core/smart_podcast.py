"""Podcast / Speech silence pause analyzer, compactor, and voice leveler."""

from __future__ import annotations

import os
from pathlib import Path
import re
import shutil
import subprocess
from typing import Any

_SUBPROCESS_FLAGS = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
_SIL_DUR_RE = re.compile(r"silence_duration:\s*([0-9]+(?:\.[0-9]+)?)", re.I)


def analyze_speech_pauses(
    path: Path,
    *,
    threshold_db: float = -38.0,
    min_pause_sec: float = 1.2,
    ffmpeg: str | None = None,
) -> dict[str, Any]:
    """Detect long speech pauses using FFmpeg silencedetect and estimate compactable time."""
    ff = ffmpeg or shutil.which("ffmpeg")
    if not ff:
        raise RuntimeError("Không tìm thấy FFmpeg.")
    src = Path(path).expanduser().resolve()
    if not src.is_file():
        raise FileNotFoundError(src)

    cmd = [
        ff, "-hide_banner", "-nostdin",
        "-i", str(src),
        "-af", f"silencedetect=noise={float(threshold_db):.1f}dB:d={float(min_pause_sec):.2f}",
        "-f", "null", "-",
    ]
    res = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        creationflags=_SUBPROCESS_FLAGS,
    )
    durs = [float(m.group(1)) for m in _SIL_DUR_RE.finditer(res.stderr or "")]
    total_pause = sum(durs)
    est_saved = sum(max(0.0, d - 0.45) for d in durs)
    return {
        "pause_count": len(durs),
        "total_pause_sec": round(total_pause, 2),
        "estimated_saved_sec": round(est_saved, 2),
    }


def build_podcast_polish_filters(
    *,
    compact_silence: bool = True,
    level_voices: bool = True,
    max_pause_sec: float = 0.45,
) -> list[str]:
    """Build FFmpeg filter chain for mic rumble removal, dead-air compaction, and voice leveling."""
    filters = ["highpass=f=75:poles=2"]
    if compact_silence:
        pause_d = max(0.2, float(max_pause_sec))
        filters.append(
            f"silenceremove=stop_periods=-1:stop_duration={pause_d:.2f}:stop_threshold=-40dB:detection=rms"
        )
    if level_voices:
        filters.append("speechnorm=e=6.25:r=0.0001:l=1")
    return filters
