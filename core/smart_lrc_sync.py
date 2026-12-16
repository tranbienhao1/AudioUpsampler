"""LRC lyric timestamp shifter and leading-silence sync calibrator."""

from __future__ import annotations

import math
import os
from pathlib import Path
import re
import shutil
import struct
import subprocess

_SUBPROCESS_FLAGS = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
_TS_RE = re.compile(r"\[(\d{1,3}):(\d{2})(?:\.(\d{1,3}))?\]")


def _parse_ts_sec(m: re.Match[str]) -> float:
    mins = int(m.group(1))
    secs = int(m.group(2))
    frac_s = m.group(3) or "0"
    frac = int(frac_s) / (10.0 ** len(frac_s))
    return (mins * 60.0) + secs + frac


def _format_ts_sec(seconds: float) -> str:
    val = max(0.0, float(seconds))
    mins = int(val // 60.0)
    rem = val - (mins * 60.0)
    whole_s = int(rem)
    cs = int(round((rem - whole_s) * 100.0))
    if cs >= 100:
        whole_s += 1
        cs = 0
    if whole_s >= 60:
        mins += 1
        whole_s = 0
    return f"[{mins:02d}:{whole_s:02d}.{cs:02d}]"


def parse_lrc_lines(text: str) -> list[tuple[list[float], str]]:
    """Parse LRC text into list of ([timestamps_sec], lyric_body) tuples."""
    parsed: list[tuple[list[float], str]] = []
    for line in (text or "").splitlines():
        times = [_parse_ts_sec(m) for m in _TS_RE.finditer(line)]
        body = _TS_RE.sub("", line).strip()
        parsed.append((times, body))
    return parsed


def shift_lrc_timestamps(text: str, offset_sec: float) -> str:
    """Shift all [mm:ss.xx] timestamps in text by offset_sec (clamped at 00:00.00)."""
    off = float(offset_sec or 0.0)

    def _repl(m: re.Match[str]) -> str:
        cur = _parse_ts_sec(m)
        return _format_ts_sec(cur + off)

    out_lines = [_TS_RE.sub(_repl, line) for line in (text or "").splitlines()]
    trailing = "\n" if text.endswith("\n") else ""
    return "\n".join(out_lines) + trailing


def batch_shift_lrc_folder(folder: Path, offset_sec: float) -> list[Path]:
    """Shift timestamps on all .lrc files recursively in folder and return modified Paths."""
    root = Path(folder).expanduser().resolve()
    if not root.is_dir():
        raise FileNotFoundError(root)

    modified: list[Path] = []
    for p in sorted(root.rglob("*.lrc"), key=lambda x: str(x).lower()):
        if not p.is_file():
            continue
        raw = p.read_text(encoding="utf-8", errors="replace")
        shifted = shift_lrc_timestamps(raw, offset_sec)
        tmp = p.with_name(f"{p.name}.tmp")
        tmp.write_text(shifted, encoding="utf-8")
        tmp.replace(p)
        modified.append(p)
    return modified


def detect_leading_silence_sec(
    path: Path,
    ffmpeg: str | None = None,
    threshold_db: float = -45.0,
) -> float:
    """Detect duration (sec) of leading silence at the beginning of path."""
    ff = ffmpeg or shutil.which("ffmpeg")
    if not ff:
        raise RuntimeError("Không tìm thấy FFmpeg.")
    src = Path(path).expanduser().resolve()
    if not src.is_file():
        raise FileNotFoundError(src)

    sr = 8000
    cmd = [
        ff, "-hide_banner", "-nostdin", "-v", "error",
        "-i", str(src),
        "-ac", "1", "-ar", str(sr),
        "-t", "15",
        "-f", "f32le", "pipe:1",
    ]
    res = subprocess.run(cmd, capture_output=True, creationflags=_SUBPROCESS_FLAGS)
    raw = res.stdout or b""
    n = len(raw) // 4
    if n <= 0:
        return 0.0

    samples = struct.unpack(f"<{n}f", raw[: n * 4])
    thr_lin = 10.0 ** (float(threshold_db) / 20.0)
    win = int(sr * 0.05)  # 50ms window
    for idx in range(0, n, win):
        chunk = samples[idx : idx + win]
        if not chunk:
            break
        rms = math.sqrt(sum(x * x for x in chunk) / float(len(chunk)))
        if rms >= thr_lin:
            return round(idx / float(sr), 2)
    return round(n / float(sr), 2)
