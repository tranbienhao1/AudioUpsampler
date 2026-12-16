"""Gapless crossfade mix builder with automatic synchronized .cue sheet generation."""

from __future__ import annotations

import os
from pathlib import Path
import shutil
import subprocess

import audio_metrics

_SUBPROCESS_FLAGS = getattr(subprocess, "CREATE_NO_WINDOW", 0) if os.name == "nt" else 0


def seconds_to_cue_time(sec: float) -> str:
    """Format seconds into CUE MM:SS:FF (75 CD frames/sec)."""
    s = max(0.0, float(sec or 0.0))
    total_frames = int(round(s * 75.0))
    frames = total_frames % 75
    total_sec = total_frames // 75
    mm = total_sec // 60
    ss = total_sec % 60
    return f"{mm:02d}:{ss:02d}:{frames:02d}"


def build_crossfade_mix(
    tracks: list[Path],
    output_flac: Path,
    *,
    crossfade_sec: float = 3.0,
    album_title: str = "AudioUpsampler Mix",
    ffmpeg: str | None = None,
) -> tuple[Path, Path]:
    """Merge >= 2 audio tracks with smooth triangular crossfades into a lossless FLAC + matching .cue."""
    if len(tracks) < 2:
        raise ValueError("Cần ít nhất 2 bài để gộp thành Mix.")
    ffmpeg_exe = ffmpeg or shutil.which("ffmpeg")
    if not ffmpeg_exe:
        raise RuntimeError("Không tìm thấy FFmpeg để gộp Mix.")

    resolved_tracks = [Path(t).expanduser().resolve() for t in tracks]
    for p in resolved_tracks:
        if not p.is_file():
            raise FileNotFoundError(p)

    durations: list[float] = []
    for p in resolved_tracks:
        info = audio_metrics.inspect_audio(p)
        durations.append(max(0.5, float(info.get("duration", 0.0) or 0.0)))

    overlaps: list[float] = []
    for i in range(len(resolved_tracks) - 1):
        d = min(float(crossfade_sec), max(0.0, min(durations[i], durations[i + 1]) * 0.4))
        overlaps.append(d)

    out_p = Path(output_flac).expanduser().resolve()
    if out_p.suffix.lower() != ".flac":
        out_p = out_p.with_suffix(".flac")
    out_p.parent.mkdir(parents=True, exist_ok=True)
    stage = out_p.with_name(f"{out_p.stem}.part.flac")
    stage.unlink(missing_ok=True)

    fc_parts: list[str] = []
    for idx in range(len(resolved_tracks)):
        fc_parts.append(f"[{idx}:a:0]aformat=sample_rates=48000:channel_layouts=stereo[a{idx}]")

    cur_lbl = "[a0]"
    for idx in range(1, len(resolved_tracks)):
        d_ov = overlaps[idx - 1]
        out_lbl = "[outa]" if idx == len(resolved_tracks) - 1 else f"[m{idx}]"
        if d_ov > 0.05:
            fc_parts.append(f"{cur_lbl}[a{idx}]acrossfade=d={d_ov:.3f}:c1=tri:c2=tri{out_lbl}")
        else:
            fc_parts.append(f"{cur_lbl}[a{idx}]concat=n=2:v=0:a=1{out_lbl}")
        cur_lbl = out_lbl

    cmd: list[str] = [ffmpeg_exe, "-hide_banner", "-nostdin", "-y", "-v", "error"]
    for p in resolved_tracks:
        cmd += ["-i", str(p)]
    cmd += [
        "-filter_complex",
        ";".join(fc_parts),
        "-map",
        "[outa]",
        "-vn",
        "-c:a",
        "flac",
        "-compression_level",
        "1",
        str(stage),
    ]

    res = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        creationflags=_SUBPROCESS_FLAGS,
    )
    if res.returncode or not stage.is_file() or stage.stat().st_size == 0:
        stage.unlink(missing_ok=True)
        raise RuntimeError(res.stderr.strip() or "Gộp Crossfade Mix thất bại")

    stage.replace(out_p)

    cue_path = out_p.with_suffix(".cue")
    cue_lines: list[str] = [
        f'TITLE "{album_title}"',
        f'FILE "{out_p.name}" WAVE',
    ]
    cursor = 0.0
    for idx, p in enumerate(resolved_tracks):
        tr_num = idx + 1
        title_clean = p.stem.replace('"', "'")
        cue_lines.append(f"  TRACK {tr_num:02d} AUDIO")
        cue_lines.append(f'    TITLE "{title_clean}"')
        cue_lines.append(f"    INDEX 01 {seconds_to_cue_time(cursor)}")
        if idx < len(overlaps):
            cursor += max(0.0, durations[idx] - overlaps[idx])
    cue_path.write_text("\n".join(cue_lines) + "\n", encoding="utf-8")
    return out_p, cue_path
