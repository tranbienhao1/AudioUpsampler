"""Silence-based lossless track splitter for Vinyl rips, compilations, and DJ mixsets."""

from __future__ import annotations

import os
from pathlib import Path
import re
import shutil
import subprocess

import audio_metrics
import smart_meta

_SUBPROCESS_FLAGS = getattr(subprocess, "CREATE_NO_WINDOW", 0) if os.name == "nt" else 0
_SIL_START_RE = re.compile(r"silence_start:\s*([-+]?\d+(?:\.\d+)?)")
_SIL_END_RE = re.compile(r"silence_end:\s*([-+]?\d+(?:\.\d+)?)")


def parse_silencedetect_log(
    stderr_text: str,
    total_duration: float,
    min_track_sec: float = 15.0,
) -> list[tuple[float, float]]:
    """Parse FFmpeg silencedetect stderr into non-silent (start, end) track intervals."""
    dur = max(0.0, float(total_duration or 0.0))
    if dur <= 0.0:
        return []

    silences: list[tuple[float, float]] = []
    cur_start: float | None = None
    for line in (stderr_text or "").splitlines():
        m_st = _SIL_START_RE.search(line)
        if m_st:
            cur_start = max(0.0, min(dur, float(m_st.group(1))))
            continue
        m_en = _SIL_END_RE.search(line)
        if m_en:
            en = max(0.0, min(dur, float(m_en.group(1))))
            st = 0.0 if cur_start is None else cur_start
            if en > st:
                silences.append((st, en))
            cur_start = None
    if cur_start is not None and dur > cur_start:
        silences.append((cur_start, dur))

    segments: list[tuple[float, float]] = []
    cursor = 0.0
    for s_st, s_en in silences:
        if s_st - cursor >= min_track_sec:
            segments.append((round(cursor, 3), round(s_st, 3)))
        cursor = max(cursor, s_en)
    if dur - cursor >= min_track_sec:
        segments.append((round(cursor, 3), round(dur, 3)))

    if len(segments) < 2:
        return [(0.0, round(dur, 3))] if dur >= min_track_sec else []
    return segments


def split_audio_by_silence(
    source: Path,
    output_dir: Path,
    *,
    noise_db: float = -42.0,
    min_silence_sec: float = 2.0,
    min_track_sec: float = 15.0,
    ffmpeg: str | None = None,
) -> list[Path]:
    """Detect silences in a long audio file and split into numbered lossless FLAC segments."""
    ffmpeg_exe = ffmpeg or shutil.which("ffmpeg")
    if not ffmpeg_exe:
        raise RuntimeError("Không tìm thấy FFmpeg để tách bài theo khoảng lặng.")

    src = Path(source).expanduser().resolve()
    if not src.is_file():
        raise FileNotFoundError(src)

    info = audio_metrics.inspect_audio(src)
    total_dur = float(info.get("duration", 0.0) or 0.0)
    if total_dur <= 0.0:
        return []

    det_cmd = [
        ffmpeg_exe,
        "-hide_banner",
        "-nostdin",
        "-i",
        str(src),
        "-vn",
        "-af",
        f"silencedetect=noise={noise_db:.1f}dB:d={min_silence_sec:.2f}",
        "-f",
        "null",
        "-",
    ]
    det_res = subprocess.run(
        det_cmd,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        creationflags=_SUBPROCESS_FLAGS,
    )
    if det_res.returncode:
        raise RuntimeError(det_res.stderr.strip() or "FFmpeg silencedetect thất bại")

    segments = parse_silencedetect_log(det_res.stderr or "", total_dur, min_track_sec=min_track_sec)
    if not segments:
        return []

    out_dir = Path(output_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    safe_stem = smart_meta.clean_output_stem(src.stem) or "track"
    total = len(segments)
    created: list[Path] = []
    for idx, (st, en) in enumerate(segments, 1):
        seg_dur = max(0.05, en - st)
        fade_out_st = max(0.0, seg_dur - 0.01)
        dest = out_dir / f"{idx:02d} - {safe_stem}_part{idx:02d}.flac"
        cmd = [
            ffmpeg_exe,
            "-hide_banner",
            "-nostdin",
            "-y",
            "-v",
            "error",
            "-ss",
            f"{st:.3f}",
            "-to",
            f"{en:.3f}",
            "-i",
            str(src),
            "-map",
            "0:a:0",
            "-vn",
            "-af",
            f"afade=t=in:st=0:d=0.01,afade=t=out:st={fade_out_st:.3f}:d=0.01",
            "-c:a",
            "flac",
            "-compression_level",
            "1",
            "-metadata",
            f"track={idx}/{total}",
            str(dest),
        ]
        res = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            creationflags=_SUBPROCESS_FLAGS,
        )
        if res.returncode or not dest.is_file() or dest.stat().st_size == 0:
            raise RuntimeError(res.stderr.strip() or f"Tách đoạn {idx:02d} thất bại")
        created.append(dest)
    return created
