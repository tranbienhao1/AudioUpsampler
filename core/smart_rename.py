"""Token-based output naming and folder templating with traversal protection."""

from __future__ import annotations

from pathlib import Path
import re
from typing import Any

import smart_meta

BUILTIN_TEMPLATES: dict[str, str] = {
    "default": "",
    "artist_album_track": "{artist}/{album}/{track} - {title}",
    "dj_bpm_key": "{key} - {bpm}BPM - {artist} - {title}",
    "flat_clean": "{artist} - {title}",
    "year_album": "{artist}/{year} - {album}/{track} - {title}",
}

TEMPLATE_LABELS: dict[str, str] = {
    "Mặc định (cạnh file / cấu trúc gốc)": "default",
    "Nghệ sĩ / Album / Track - Tên bài": "artist_album_track",
    "DJ (Camelot - BPM - Nghệ sĩ - Tên bài)": "dj_bpm_key",
    "Phẳng gọn (Nghệ sĩ - Tên bài)": "flat_clean",
    "Nghệ sĩ / Năm - Album / Track - Tên bài": "year_album",
}

_TOKEN_RE = re.compile(r"\{([a-zA-Z0-9_]+)\}")
_YEAR_RE = re.compile(r"(19\d{2}|20\d{2})")


def extract_track_tokens(
    source: Path,
    *,
    sample_rate: int = 48000,
    output_format: str = "flac16",
    tags: dict[str, str] | None = None,
    extra: dict[str, Any] | None = None,
) -> dict[str, str]:
    """Extract sanitized metadata tokens for path/filename template rendering."""
    low_tags = {str(k).lower(): str(v).strip() for k, v in (tags or {}).items() if v}
    ext_map = {str(k).lower(): str(v).strip() for k, v in (extra or {}).items() if v is not None}

    inferred = smart_meta.infer_clean_tags(source, low_tags)
    artist = inferred.get("artist") or "Unknown Artist"
    title = inferred.get("title") or smart_meta.clean_output_stem(source.stem)
    album = low_tags.get("album") or ext_map.get("album") or "Singles"

    raw_track = low_tags.get("track") or low_tags.get("tracknumber") or ext_map.get("track") or ""
    track_head = raw_track.split("/", 1)[0].strip()
    if track_head.isdigit():
        track = f"{int(track_head):02d}"
    else:
        track = "00"

    raw_date = low_tags.get("date") or low_tags.get("year") or ext_map.get("year") or ""
    ym = _YEAR_RE.search(raw_date)
    year = ym.group(1) if ym else "0000"

    raw_bpm = low_tags.get("bpm") or low_tags.get("tbpm") or ext_map.get("bpm") or ""
    bpm = ""
    if raw_bpm:
        try:
            bpm_val = float(raw_bpm)
            if bpm_val > 0:
                bpm = str(int(round(bpm_val)))
        except ValueError:
            bpm = smart_meta.sanitize_filename_part(raw_bpm, max_len=8)

    raw_key = (
        low_tags.get("initialkey")
        or low_tags.get("key")
        or ext_map.get("key")
        or ext_map.get("camelot")
        or ""
    )
    key = smart_meta.sanitize_filename_part(raw_key.upper(), max_len=12)

    sr_hz = int(sample_rate or 48000)
    sr_str = f"{sr_hz // 1000}kHz" if sr_hz % 1000 == 0 else f"{sr_hz}Hz"

    return {
        "artist": smart_meta.sanitize_filename_part(artist, max_len=64) or "Unknown Artist",
        "album": smart_meta.sanitize_filename_part(album, max_len=64) or "Singles",
        "title": smart_meta.sanitize_filename_part(title, max_len=96) or "audio_output",
        "track": track,
        "year": year,
        "bpm": bpm,
        "key": key,
        "sr": sr_str,
        "fmt": smart_meta.sanitize_filename_part(output_format.upper(), max_len=16) or "FLAC16",
    }


def render_output_path(
    template: str,
    tokens: dict[str, str],
    base_dir: Path,
    ext: str,
) -> Path:
    """Render a template safely inside base_dir, preventing path traversal and invalid chars."""
    resolved_tpl = BUILTIN_TEMPLATES.get((template or "").strip(), template or "").strip()
    if not resolved_tpl:
        resolved_tpl = "{title}"

    low_tokens = {str(k).lower(): str(v) for k, v in tokens.items()}
    substituted = _TOKEN_RE.sub(lambda m: low_tokens.get(m.group(1).lower(), ""), resolved_tpl)

    raw_parts = re.split(r"[/\\]+", substituted)
    safe_parts: list[str] = []
    for part in raw_parts:
        stripped = part.strip()
        if not stripped or stripped in (".", ".."):
            continue
        cleaned = smart_meta.sanitize_filename_part(stripped, max_len=120)
        if cleaned and cleaned not in (".", ".."):
            safe_parts.append(cleaned)

    if not safe_parts:
        safe_parts = [low_tokens.get("title") or "audio_output"]

    base_root = Path(base_dir).expanduser().resolve()
    clean_ext = ext.lstrip(".") or "flac"
    safe_parts[-1] = f"{safe_parts[-1]}.{clean_ext}"

    candidate = base_root.joinpath(*safe_parts).resolve()
    if not candidate.is_relative_to(base_root):
        candidate = (base_root / safe_parts[-1]).resolve()
    return candidate
