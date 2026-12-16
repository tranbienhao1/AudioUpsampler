"""Instant heuristic output size and processing time estimator for queued tracks."""

from __future__ import annotations

from pathlib import Path
from typing import Any

_PCM_EXTS = frozenset({".wav", ".aiff", ".aif"})
_LOSSLESS_EXTS = frozenset({".flac", ".alac", ".wv", ".ape"})
_SPEED_FACTORS: dict[str, float] = {
    "off": 0.03,
    "music": 0.05,
    "dj": 0.06,
    "master": 0.07,
    "enhance": 0.06,
    "hiss": 0.07,
    "voice": 0.08,
    "vinyl": 0.12,
    "dereverb": 0.15,
    "ai": 0.10,
    "deep": 0.12,
    "ai_novasr": 0.12,
    "ai_apbwe": 0.25,
    "ai_apollo": 0.22,
    "ai_sr": 0.25,
    "restore_pro": 0.28,
    "auto": 0.25,
    "stem_pro": 0.45,
    "stem_roformer": 0.50,
    "stem_demucs": 0.55,
    "stem_hq": 0.70,
    "master_ai": 0.85,
    "musical_4stem": 0.85,
}


def estimate_duration_from_size_sec(path: Path) -> float:
    """Estimate audio duration in seconds from file size and extension without spawning ffprobe."""
    try:
        sz = float(path.stat().st_size)
    except OSError:
        return 0.0
    if sz <= 0:
        return 0.0
    ext = path.suffix.lower()
    if ext in _PCM_EXTS:
        bps = 176400.0
    elif ext in _LOSSLESS_EXTS:
        bps = 115000.0
    else:
        bps = 28000.0
    return max(1.0, sz / bps)


def estimate_output_mb(
    duration_sec: float,
    output_format: str,
    sample_rate: int,
    channels: int = 2,
) -> float:
    """Estimate output file size in MB for a given duration, format, and sample rate."""
    dur = max(0.0, float(duration_sec or 0.0))
    if dur <= 0.0:
        return 0.0
    sr = 48000 if int(sample_rate or 0) <= 0 else int(sample_rate)
    ch = max(1, int(channels or 2))
    fmt = (output_format or "flac16").lower()

    if fmt == "m4a":
        return round((256000.0 / 8.0) * dur / (1024.0 * 1024.0), 2)
    if fmt == "opus":
        return round((192000.0 / 8.0) * dur / (1024.0 * 1024.0), 2)

    if fmt == "wav24":
        raw_bytes = sr * ch * 3.0 * dur
        return round(raw_bytes / (1024.0 * 1024.0), 2)
    if fmt == "flac24":
        raw_bytes = sr * ch * 3.0 * dur * 0.64
        return round(raw_bytes / (1024.0 * 1024.0), 2)
    if fmt == "alac":
        raw_bytes = sr * ch * 2.0 * dur * 0.62
        return round(raw_bytes / (1024.0 * 1024.0), 2)
    # Default: flac16
    raw_bytes = sr * ch * 2.0 * dur * 0.58
    return round(raw_bytes / (1024.0 * 1024.0), 2)


def estimate_processing_sec(
    duration_sec: float,
    clean: str,
    has_gpu: bool = True,
) -> float:
    """Estimate wall-clock processing time in seconds from duration, AI mode, and GPU presence."""
    dur = max(0.0, float(duration_sec or 0.0))
    if dur <= 0.0:
        return 0.0
    factor = _SPEED_FACTORS.get((clean or "auto").lower(), 0.20)
    if not has_gpu:
        factor *= 3.0
    return round(max(1.0, dur * factor), 1)


def summarize_queue_estimate(
    files: list[Path],
    output_format: str,
    sample_rate: int,
    clean: str,
    has_gpu: bool = True,
) -> dict[str, Any]:
    """Summarize total queued files, estimated output MB, and estimated runtime."""
    count = len(files)
    if count == 0:
        return {"count": 0, "total_dur_sec": 0.0, "est_mb": 0.0, "est_sec": 0.0, "label": ""}

    total_dur = sum(estimate_duration_from_size_sec(p) for p in files)
    est_mb = round(estimate_output_mb(total_dur, output_format, sample_rate), 1)
    est_sec = estimate_processing_sec(total_dur, clean, has_gpu=has_gpu)

    dur_str = f"{total_dur / 60.0:.1f}p" if total_dur >= 60.0 else f"{total_dur:.0f}s"
    if est_sec >= 60.0:
        eta_str = f"~{int(est_sec // 60)}p{int(est_sec % 60):02d}s"
    else:
        eta_str = f"~{int(round(est_sec))}s"
    label = f"Hàng đợi: {count} tệp (~{dur_str}) | Ước tính xuất: ~{est_mb:.0f} MB | Dự kiến: {eta_str}"
    return {
        "count": count,
        "total_dur_sec": round(total_dur, 1),
        "est_mb": est_mb,
        "est_sec": est_sec,
        "label": label,
    }
