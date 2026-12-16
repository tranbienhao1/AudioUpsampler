"""Lightweight acoustic genre & mood classifier using FFmpeg PCM + envelope features."""

from __future__ import annotations

import math
import os
from pathlib import Path
import re
import shutil
import struct
import subprocess
from typing import Any

_SUBPROCESS_FLAGS = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
_SPEECH_RE = re.compile(r"(?:podcast|speech|talk|interview|audiobook|lecture)", re.I)
_ACOUSTIC_RE = re.compile(r"(?:classical|piano|acoustic|jazz|orchestra|violin|cello)", re.I)
_EDM_RE = re.compile(r"(?:edm|club|dj|techno|house|trance|dubstep|remix|mixset)", re.I)
_CHILL_RE = re.compile(r"(?:lofi|lo-fi|chill|ambient|sleep|study|relax)", re.I)


def classify_track_mood(
    path: Path,
    ffmpeg: str | None = None,
    max_sec: float = 30.0,
) -> dict[str, Any]:
    """Classify track genre & mood using acoustic energy/crest/ZCR/silence features."""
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
        "-t", f"{max(1.0, float(max_sec)):.2f}",
        "-f", "f32le", "pipe:1",
    ]
    res = subprocess.run(cmd, capture_output=True, creationflags=_SUBPROCESS_FLAGS)
    raw = res.stdout or b""
    n = len(raw) // 4
    if n <= 0:
        return {
            "path": str(src),
            "name": src.name,
            "genre": "Unknown",
            "mood": "Neutral",
            "energy_score": 0.0,
            "crest_db": 0.0,
            "zcr": 0.0,
            "silence_ratio": 1.0,
        }

    samples = struct.unpack(f"<{n}f", raw[: n * 4])
    sum_sq = 0.0
    peak = 0.0
    zero_cross = 0
    prev_pos = samples[0] >= 0.0
    for s in samples:
        a = abs(s)
        sum_sq += s * s
        if a > peak:
            peak = a
        cur_pos = s >= 0.0
        if cur_pos != prev_pos:
            zero_cross += 1
            prev_pos = cur_pos

    rms = math.sqrt(sum_sq / float(n))
    crest_db = 20.0 * math.log10((peak + 1e-9) / (rms + 1e-9))
    zcr = zero_cross / float(max(1, n - 1))

    win = int(sr * 0.1)  # 100ms frames
    silent_frames = 0
    total_frames = 0
    for i in range(0, n, win):
        chunk = samples[i : i + win]
        if not chunk:
            break
        total_frames += 1
        f_rms = math.sqrt(sum(x * x for x in chunk) / float(len(chunk)))
        if f_rms < 0.015:
            silent_frames += 1
    silence_ratio = silent_frames / float(max(1, total_frames))

    # Map RMS (typically 0.02..0.35) + active density to 0..100 energy score
    rms_norm = min(1.0, max(0.0, (rms - 0.01) / 0.25))
    energy_score = min(100.0, max(0.0, (rms_norm * 75.0) + ((1.0 - silence_ratio) * 25.0)))

    stem_hint = src.stem
    if _SPEECH_RE.search(stem_hint) or (silence_ratio > 0.25 and energy_score < 60.0):
        genre, mood = "Speech/Podcast", "Talk"
    elif _ACOUSTIC_RE.search(stem_hint) or (crest_db >= 14.0 and energy_score < 45.0):
        genre, mood = "Acoustic/Classical", "Dynamic"
    elif _EDM_RE.search(stem_hint) or (energy_score >= 62.0 and crest_db < 11.0):
        genre, mood = "Electronic/EDM", "High-Energy"
    elif _CHILL_RE.search(stem_hint) or energy_score < 40.0:
        genre, mood = "Ambient/Lo-Fi", "Chill"
    else:
        genre = "Pop/Rock"
        mood = "Upbeat" if energy_score >= 52.0 else "Balanced"

    return {
        "path": str(src),
        "name": src.name,
        "genre": genre,
        "mood": mood,
        "energy_score": round(energy_score, 1),
        "crest_db": round(crest_db, 2),
        "zcr": round(zcr, 4),
        "silence_ratio": round(silence_ratio, 3),
    }


def classify_queue_mood(paths: list[Path]) -> tuple[list[dict[str, Any]], str]:
    """Classify a list of audio files and return (results, Vietnamese summary)."""
    results = [classify_track_mood(Path(p)) for p in paths]
    counts: dict[str, int] = {}
    for it in results:
        g = str(it.get("genre") or "Unknown")
        counts[g] = counts.get(g, 0) + 1
    top_str = ", ".join(f"{k}: {v}" for k, v in sorted(counts.items(), key=lambda kv: -kv[1]))
    summary = f"Phân loại {len(results)} bài ({top_str})" if results else "Không có tệp nào."
    return results, summary
