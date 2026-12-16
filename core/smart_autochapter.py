"""Auto-chapter boundary detector and CUE / FFMETADATA1 generator for long tracks."""

from __future__ import annotations

from pathlib import Path
from typing import Any


def detect_chapter_boundaries(
    path: Path,
    *,
    min_silence_sec: float = 1.5,
    min_chapter_sec: float = 45.0,
    fallback_interval_sec: float = 300.0,
    total_duration_sec: float | None = None,
    silence_points: list[float] | None = None,
) -> list[dict[str, Any]]:
    """Compute clean chapter segments from silence gaps or fallback fixed intervals."""
    src = Path(path).expanduser().resolve()
    total_dur = float(total_duration_sec or 0.0)
    if total_dur <= 0.0:
        try:
            from audio_metrics import inspect_audio

            info = inspect_audio(src)
            total_dur = float(info.get("duration") or 0.0)
        except Exception:
            total_dur = 0.0

    if total_dur <= 0.0:
        return []

    raw_points: list[float] = []
    if silence_points is not None:
        raw_points = [float(x) for x in silence_points if 0.0 < float(x) < total_dur]
    else:
        try:
            import smart_split

            mids = smart_split.detect_silence_midpoints(src, min_silence_sec=min_silence_sec)
            raw_points = [float(x) for x in mids if 0.0 < float(x) < total_dur]
        except Exception:
            raw_points = []

    raw_points.sort()
    cuts: list[float] = [0.0]
    min_gap = max(1.0, float(min_chapter_sec))
    for pt in raw_points:
        if pt - cuts[-1] >= min_gap and (total_dur - pt) >= min_gap * 0.5:
            cuts.append(pt)

    if len(cuts) == 1 and float(fallback_interval_sec) > 0.0 and total_dur > float(fallback_interval_sec) * 1.2:
        step = float(fallback_interval_sec)
        t = step
        while total_dur - t >= step * 0.4:
            cuts.append(t)
            t += step

    cuts.append(total_dur)
    chapters: list[dict[str, Any]] = []
    for idx in range(len(cuts) - 1):
        chapters.append({
            "index": idx + 1,
            "start_sec": round(cuts[idx], 3),
            "end_sec": round(cuts[idx + 1], 3),
            "title": f"Part {idx + 1:02d}",
        })
    return chapters


def _fmt_cue_time(seconds: float) -> str:
    tot_frames = max(0, int(round(float(seconds) * 75.0)))
    mins, rem_frames = divmod(tot_frames, 75 * 60)
    secs, frames = divmod(rem_frames, 75)
    return f"{mins:02d}:{secs:02d}:{frames:02d}"


def write_cue_from_chapters(
    audio_path: Path,
    chapters: list[dict[str, Any]],
    cue_path: Path | None = None,
) -> Path:
    """Write a UTF-8 .cue sheet referencing audio_path with MM:SS:FF INDEX 01 markers."""
    aud = Path(audio_path).expanduser().resolve()
    out_cue = Path(cue_path).expanduser().resolve() if cue_path is not None else aud.with_suffix(".cue")
    out_cue.parent.mkdir(parents=True, exist_ok=True)

    ext = aud.suffix.lstrip(".").upper()
    cue_fmt = ext if ext in ("WAVE", "WAV", "MP3", "AIFF") else "WAVE"
    lines = [
        f'TITLE "{aud.stem}"',
        f'FILE "{aud.name}" {cue_fmt}',
    ]
    for ch in chapters:
        idx = int(ch.get("index", 1))
        title = str(ch.get("title") or f"Part {idx:02d}").replace('"', "'")
        ts = _fmt_cue_time(float(ch.get("start_sec", 0.0)))
        lines.append(f"  TRACK {idx:02d} AUDIO")
        lines.append(f'    TITLE "{title}"')
        lines.append(f"    INDEX 01 {ts}")

    out_cue.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out_cue


def write_ffmetadata_chapters(chapters: list[dict[str, Any]], meta_path: Path) -> Path:
    """Write an FFmpeg ;FFMETADATA1 chapter file."""
    out_meta = Path(meta_path).expanduser().resolve()
    out_meta.parent.mkdir(parents=True, exist_ok=True)

    lines = [";FFMETADATA1"]
    for ch in chapters:
        start_ms = max(0, int(round(float(ch.get("start_sec", 0.0)) * 1000.0)))
        end_ms = max(start_ms + 1, int(round(float(ch.get("end_sec", 0.0)) * 1000.0)))
        title = str(ch.get("title") or f"Part {int(ch.get('index', 1)):02d}")
        lines.extend([
            "[CHAPTER]",
            "TIMEBASE=1/1000",
            f"START={start_ms}",
            f"END={end_ms}",
            f"title={title}",
        ])
    out_meta.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out_meta
