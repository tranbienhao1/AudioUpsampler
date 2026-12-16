"""CUE sheet parser & lossless FFmpeg album-image splitter."""

from __future__ import annotations

import os
from pathlib import Path
import re
import shutil
import subprocess
from typing import Any

import smart_meta

_SUBPROCESS_FLAGS = getattr(subprocess, "CREATE_NO_WINDOW", 0) if os.name == "nt" else 0
_FILE_RE = re.compile(r'^\s*FILE\s+"([^"]+)"', re.I)
_TRACK_RE = re.compile(r"^\s*TRACK\s+(\d+)\s+AUDIO", re.I)
_INDEX01_RE = re.compile(r"^\s*INDEX\s+01\s+(\d+:\d+:\d+)", re.I)
_TITLE_RE = re.compile(r'^\s*TITLE\s+"([^"]*)"', re.I)
_PERF_RE = re.compile(r'^\s*PERFORMER\s+"([^"]*)"', re.I)
_AUDIO_FALLBACK_EXTS = (".flac", ".wav", ".ape", ".wv", ".alac", ".mp3")


def cue_time_to_seconds(mmssff: str) -> float:
    """Convert CUE MM:SS:FF (75 CD frames/sec) timestamp string into seconds."""
    parts = (mmssff or "").strip().split(":")
    if len(parts) != 3:
        raise ValueError(f"Định dạng thời gian CUE không hợp lệ: {mmssff}")
    mm, ss, ff = int(parts[0]), int(parts[1]), int(parts[2])
    return float(mm * 60 + ss) + float(ff) / 75.0


def _read_cue_text(cue_path: Path) -> str:
    for enc in ("utf-8-sig", "utf-8", "cp1252", "latin-1"):
        try:
            return cue_path.read_text(encoding=enc)
        except UnicodeDecodeError:
            continue
    return cue_path.read_text(encoding="utf-8", errors="replace")


def parse_cue_sheet(cue_path: Path) -> dict[str, Any]:
    """Parse a .cue sheet into album metadata, resolved audio file path, and track list."""
    cue_p = Path(cue_path).expanduser().resolve()
    if not cue_p.is_file():
        raise FileNotFoundError(cue_p)

    album_title = ""
    album_performer = ""
    ref_file: Path | None = None
    tracks: list[dict[str, Any]] = []
    cur_track: dict[str, Any] | None = None

    for raw_line in _read_cue_text(cue_p).splitlines():
        m_file = _FILE_RE.match(raw_line)
        if m_file and ref_file is None:
            cand = cue_p.parent / m_file.group(1)
            if cand.is_file():
                ref_file = cand
            continue
        m_tr = _TRACK_RE.match(raw_line)
        if m_tr:
            if cur_track is not None:
                tracks.append(cur_track)
            cur_track = {
                "number": int(m_tr.group(1)),
                "title": "",
                "performer": "",
                "start_sec": 0.0,
                "end_sec": None,
            }
            continue
        m_title = _TITLE_RE.match(raw_line)
        if m_title:
            val = m_title.group(1).strip()
            if cur_track is not None:
                cur_track["title"] = val
            elif not album_title:
                album_title = val
            continue
        m_perf = _PERF_RE.match(raw_line)
        if m_perf:
            val = m_perf.group(1).strip()
            if cur_track is not None:
                cur_track["performer"] = val
            elif not album_performer:
                album_performer = val
            continue
        m_idx = _INDEX01_RE.match(raw_line)
        if m_idx and cur_track is not None:
            cur_track["start_sec"] = cue_time_to_seconds(m_idx.group(1))
            continue

    if cur_track is not None:
        tracks.append(cur_track)

    if ref_file is None:
        for ext in _AUDIO_FALLBACK_EXTS:
            cand = cue_p.with_suffix(ext)
            if cand.is_file():
                ref_file = cand
                break
    if ref_file is None or not ref_file.is_file():
        raise FileNotFoundError(f"Không tìm thấy tệp nhạc nguồn cho CUE: {cue_p.name}")

    for i in range(len(tracks) - 1):
        tracks[i]["end_sec"] = tracks[i + 1]["start_sec"]
        if not tracks[i]["performer"]:
            tracks[i]["performer"] = album_performer
    if tracks and not tracks[-1]["performer"]:
        tracks[-1]["performer"] = album_performer

    return {
        "file": ref_file,
        "album": album_title,
        "performer": album_performer,
        "tracks": tracks,
    }


def split_cue_tracks(cue_path: Path, output_dir: Path, ffmpeg: str | None = None) -> list[Path]:
    """Split a CUE album image losslessly into numbered FLAC tracks with tags."""
    ffmpeg_exe = ffmpeg or shutil.which("ffmpeg")
    if not ffmpeg_exe:
        raise RuntimeError("Không tìm thấy FFmpeg để tách file .cue.")
    parsed = parse_cue_sheet(cue_path)
    src_audio: Path = parsed["file"]
    tracks: list[dict[str, Any]] = parsed["tracks"]
    if not tracks:
        raise ValueError(f"Tệp CUE không có track nào: {cue_path.name}")

    out_dir = Path(output_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    total = len(tracks)
    created: list[Path] = []
    for tr in tracks:
        num = int(tr["number"])
        title = str(tr.get("title") or f"Track {num:02d}")
        artist = str(tr.get("performer") or parsed.get("performer") or "")
        album = str(parsed.get("album") or "")
        safe_title = smart_meta.sanitize_filename_part(title, max_len=90) or f"Track_{num:02d}"
        dest = out_dir / f"{num:02d} - {safe_title}.flac"

        cmd = [
            ffmpeg_exe,
            "-hide_banner",
            "-nostdin",
            "-y",
            "-v",
            "error",
            "-ss",
            f"{float(tr['start_sec']):.6f}",
        ]
        if tr.get("end_sec") is not None:
            cmd += ["-to", f"{float(tr['end_sec']):.6f}"]
        cmd += [
            "-i",
            str(src_audio),
            "-map",
            "0:a:0",
            "-vn",
            "-c:a",
            "flac",
            "-compression_level",
            "1",
            "-metadata",
            f"title={title}",
            "-metadata",
            f"track={num}/{total}",
        ]
        if artist:
            cmd += ["-metadata", f"artist={artist}"]
        if album:
            cmd += ["-metadata", f"album={album}"]
        cmd.append(str(dest))

        res = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            creationflags=_SUBPROCESS_FLAGS,
        )
        if res.returncode or not dest.is_file() or dest.stat().st_size == 0:
            raise RuntimeError(res.stderr.strip() or f"Tách CUE track {num:02d} thất bại")
        created.append(dest)
    return created
