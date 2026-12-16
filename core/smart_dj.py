"""Pure-NumPy BPM (tempo) and Musical Key / Camelot Wheel analyzer via FFmpeg PCM."""

from __future__ import annotations

import os
from pathlib import Path
import shutil
import subprocess
from typing import Any

import numpy as np

_SUBPROCESS_FLAGS = getattr(subprocess, "CREATE_NO_WINDOW", 0) if os.name == "nt" else 0

_NOTE_NAMES = ("C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B")
_MAJOR_CAMELOT = ("8B", "3B", "10B", "5B", "12B", "7B", "2B", "9B", "4B", "11B", "6B", "1B")
_MINOR_CAMELOT = ("5A", "12A", "7A", "2A", "9A", "4A", "11A", "6A", "1A", "8A", "3A", "10A")

# Krumhansl-Schmuckler tonal profiles (C-rooted)
_KS_MAJOR = np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88], dtype=np.float64)
_KS_MINOR = np.array([6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17], dtype=np.float64)


def estimate_bpm_from_pcm(pcm: np.ndarray, sr: int = 11025) -> float:
    """Estimate tempo in BPM (65..185) using spectral-flux onset autocorrelation."""
    arr = np.asarray(pcm, dtype=np.float32).ravel()
    if sr <= 0 or arr.size < sr * 4:
        return 0.0

    frame = 512
    hop = 256
    n_frames = 1 + (arr.size - frame) // hop
    if n_frames < 16:
        return 0.0

    win = np.hanning(frame).astype(np.float32)
    idx = np.arange(frame)[None, :] + (np.arange(n_frames)[:, None] * hop)
    spec = np.abs(np.fft.rfft(arr[idx] * win[None, :], axis=1))

    diff = np.diff(spec, axis=0, prepend=spec[:1])
    onset = np.sum(np.maximum(diff, 0.0), axis=1).astype(np.float64)
    onset -= np.mean(onset)
    var = float(np.dot(onset, onset))
    if var < 1e-9:
        return 0.0

    n_fft = 1 << int(np.ceil(np.log2(2 * onset.size)))
    ac = np.fft.irfft(np.abs(np.fft.rfft(onset, n=n_fft)) ** 2, n=n_fft)[: onset.size]
    ac /= var

    fps = float(sr) / float(hop)
    min_lag = max(2, int(round((60.0 / 185.0) * fps)))
    max_lag = min(ac.size - 1, int(round((60.0 / 65.0) * fps)))
    if max_lag <= min_lag:
        return 0.0

    lags = np.arange(min_lag, max_lag + 1, dtype=np.float64)
    bpms = (60.0 * fps) / lags
    prior = np.exp(-0.5 * ((bpms - 120.0) / 45.0) ** 2)
    scores = ac[min_lag : max_lag + 1] * prior
    best_idx = int(np.argmax(scores))
    return round(float(bpms[best_idx]), 1)


def estimate_key_from_pcm(pcm: np.ndarray, sr: int = 11025) -> tuple[str, str, float]:
    """Estimate musical key, Camelot code, and confidence via Krumhansl-Schmuckler chroma correlation."""
    arr = np.asarray(pcm, dtype=np.float32).ravel()
    frame = 4096
    hop = 2048
    if sr <= 0 or arr.size < frame:
        return "", "", 0.0

    n_frames = 1 + (arr.size - frame) // hop
    win = np.hanning(frame).astype(np.float32)
    idx = np.arange(frame)[None, :] + (np.arange(n_frames)[:, None] * hop)
    mag = np.mean(np.abs(np.fft.rfft(arr[idx] * win[None, :], axis=1)), axis=0)

    freqs = np.fft.rfftfreq(frame, d=1.0 / float(sr))
    mask = (freqs >= 65.0) & (freqs <= 2000.0)
    if not np.any(mask):
        return "", "", 0.0

    midi = np.round(12.0 * np.log2(freqs[mask] / 440.0) + 69.0).astype(np.int32)
    pc = midi % 12
    chroma = np.bincount(pc, weights=mag[mask], minlength=12).astype(np.float64)
    if float(np.sum(chroma)) < 1e-8 or float(np.std(chroma)) < 1e-9:
        return "", "", 0.0

    c_norm = chroma - np.mean(chroma)
    c_den = float(np.linalg.norm(c_norm))
    if c_den < 1e-9:
        return "", "", 0.0

    best_key = ""
    best_cam = ""
    best_corr = -1.0
    for root in range(12):
        for mode_label, prof, cam_tbl in (
            ("major", _KS_MAJOR, _MAJOR_CAMELOT),
            ("minor", _KS_MINOR, _MINOR_CAMELOT),
        ):
            shifted = np.roll(prof, root)
            p_norm = shifted - np.mean(shifted)
            corr = float(np.dot(c_norm, p_norm)) / (c_den * float(np.linalg.norm(p_norm)))
            if corr > best_corr:
                best_corr = corr
                best_key = f"{_NOTE_NAMES[root]} {mode_label}"
                best_cam = cam_tbl[root]

    return best_key, best_cam, round(max(0.0, best_corr), 3)


def analyze_bpm_and_key(
    source: Path,
    *,
    max_sec: float = 60.0,
    ffmpeg: str | None = None,
) -> dict[str, Any]:
    """Decode up to max_sec mono 11025 Hz PCM via FFmpeg and estimate BPM + Camelot Key."""
    ffmpeg_exe = ffmpeg or shutil.which("ffmpeg")
    if not ffmpeg_exe:
        return {"bpm": 0.0, "key": "", "camelot": "", "key_confidence": 0.0, "label": ""}

    src = Path(source).expanduser().resolve()
    if not src.is_file():
        return {"bpm": 0.0, "key": "", "camelot": "", "key_confidence": 0.0, "label": ""}

    cmd = [
        ffmpeg_exe,
        "-hide_banner",
        "-nostdin",
        "-v",
        "error",
        "-t",
        f"{float(max_sec):.1f}",
        "-i",
        str(src),
        "-map",
        "0:a:0",
        "-vn",
        "-ac",
        "1",
        "-ar",
        "11025",
        "-f",
        "f32le",
        "pipe:1",
    ]
    try:
        res = subprocess.run(cmd, capture_output=True, creationflags=_SUBPROCESS_FLAGS)
        if res.returncode or not res.stdout:
            return {"bpm": 0.0, "key": "", "camelot": "", "key_confidence": 0.0, "label": ""}
        pcm = np.frombuffer(res.stdout, dtype="<f4")
        bpm = estimate_bpm_from_pcm(pcm, sr=11025)
        key_name, camelot, conf = estimate_key_from_pcm(pcm, sr=11025)
        parts: list[str] = []
        if bpm > 0.0:
            parts.append(f"{bpm:.1f} BPM")
        if key_name and camelot:
            parts.append(f"{key_name} ({camelot})")
        return {
            "bpm": bpm,
            "key": key_name,
            "camelot": camelot,
            "key_confidence": conf,
            "label": " | ".join(parts),
        }
    except Exception:
        return {"bpm": 0.0, "key": "", "camelot": "", "key_confidence": 0.0, "label": ""}
