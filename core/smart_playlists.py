"""Curated smart .m3u8 playlist generator by Mood, Genre, BPM, Duration, and Hi-Res."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable

_AUDIO_EXTS = frozenset({
    ".mp3", ".wav", ".flac", ".m4a", ".aac", ".ogg", ".opus", ".webm", ".wma", ".alac", ".aiff", ".aif",
})
_IGNORE_DIRS = frozenset({"_quarantine", "_previews", "_playlists", "_originals_done", "_tracks", "_split", "_stems"})


def _write_m3u8(playlist_path: Path, track_paths: list[Path], base_dir: Path) -> Path:
    lines = ["#EXTM3U"]
    for tp in track_paths:
        lines.append(f"#EXTINF:-1,{tp.stem}")
        try:
            rel = tp.resolve().relative_to(base_dir.resolve()).as_posix()
            lines.append(rel)
        except ValueError:
            lines.append(tp.resolve().as_posix())
    playlist_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return playlist_path


def build_smart_playlists(tracks: list[dict[str, Any]], output_dir: Path) -> dict[str, Path]:
    """Bucket track metadata dicts into curated .m3u8 playlists inside output_dir/_playlists."""
    out_root = Path(output_dir).expanduser().resolve()
    pl_dir = out_root / "_playlists"
    pl_dir.mkdir(parents=True, exist_ok=True)

    buckets: dict[str, list[Path]] = {
        "High_Energy_Workout.m3u8": [],
        "Chill_LoFi_Focus.m3u8": [],
        "DJ_Club_Ready.m3u8": [],
        "Long_Mixsets.m3u8": [],
        "HiRes_Audiophile.m3u8": [],
    }

    for tr in tracks:
        raw_p = tr.get("path")
        if not raw_p:
            continue
        tp = Path(raw_p)
        mood = str(tr.get("mood") or "")
        genre = str(tr.get("genre") or "")
        bpm = float(tr.get("bpm") or 0.0)
        dur = float(tr.get("duration") or 0.0)
        sr = int(tr.get("sample_rate") or 0)

        if mood in ("High-Energy", "Upbeat") or bpm >= 122.0:
            buckets["High_Energy_Workout.m3u8"].append(tp)
        if mood in ("Chill", "Dynamic") or any(k in genre for k in ("Lo-Fi", "Ambient", "Acoustic")):
            buckets["Chill_LoFi_Focus.m3u8"].append(tp)
        if (115.0 <= bpm <= 138.0) or ("EDM" in genre):
            buckets["DJ_Club_Ready.m3u8"].append(tp)
        if dur >= 900.0:
            buckets["Long_Mixsets.m3u8"].append(tp)
        if sr >= 88200:
            buckets["HiRes_Audiophile.m3u8"].append(tp)

    written: dict[str, Path] = {}
    for fname, items in buckets.items():
        if items:
            written[fname] = _write_m3u8(pl_dir / fname, items, pl_dir)
    return written


def scan_and_build_playlists(
    target_dir: Path,
    *,
    probe_fn: Callable[[Path], dict[str, Any]] | None = None,
) -> dict[str, Path]:
    """Scan audio files in target_dir and generate smart .m3u8 playlists in _playlists/."""
    root = Path(target_dir).expanduser().resolve()
    if not root.is_dir():
        raise FileNotFoundError(root)

    files: list[Path] = []
    for p in sorted(root.rglob("*"), key=lambda x: str(x).lower()):
        if not p.is_file() or p.suffix.lower() not in _AUDIO_EXTS:
            continue
        rel_parts = p.relative_to(root).parts[:-1]
        if any(part.lower() in _IGNORE_DIRS for part in rel_parts):
            continue
        files.append(p)

    tracks: list[dict[str, Any]] = []
    for p in files:
        if probe_fn is not None:
            tracks.append(probe_fn(p))
            continue
        meta: dict[str, Any] = {"path": p, "duration": 0.0, "sample_rate": 0, "bpm": 0.0, "genre": "", "mood": ""}
        try:
            from audio_metrics import inspect_audio

            info = inspect_audio(p)
            meta["duration"] = float(info.get("duration") or 0.0)
            meta["sample_rate"] = int(info.get("sample_rate") or 0)
            tags = info.get("tags") or {}
            if isinstance(tags, dict) and tags.get("bpm"):
                meta["bpm"] = float(tags["bpm"])
        except Exception:
            pass
        try:
            import smart_mood

            m_res = smart_mood.classify_track_mood(p)
            meta["genre"] = m_res["genre"]
            meta["mood"] = m_res["mood"]
        except Exception:
            pass
        tracks.append(meta)

    return build_smart_playlists(tracks, root)
