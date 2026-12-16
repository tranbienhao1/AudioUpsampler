"""Mojibake encoding repair & smart title-case metadata tag normalizer."""

from __future__ import annotations

import os
from pathlib import Path
import re
import shutil
import subprocess

import smart_meta

_SUBPROCESS_FLAGS = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
_PRESERVE_UPPER = frozenset({
    "DJ", "EDM", "OST", "MV", "VIP", "HQ", "HD", "4K", "BPM",
    "FLAC", "MP3", "WAV", "LOFI", "II", "III", "IV", "UK", "US", "TV", "NCS",
})
_LOWER_CONNECTORS = frozenset({
    "ft", "ft.", "feat", "feat.", "vs", "vs.", "x", "and", "of", "the", "in", "on", "at", "to", "for",
})
_MOJIBAKE_MARKERS = ("Ã", "Â", "Ä", "Å", "Æ", "á»", "áº", "â€", "Ä‘", "Æ°", "Æ¡")
_SPACE_RE = re.compile(r"\s{2,}")


def _mojibake_score(text: str) -> int:
    return sum(text.count(m) for m in _MOJIBAKE_MARKERS)


def fix_mojibake(text: str) -> str:
    """Repair common UTF-8-decoded-as-Latin1/CP1252 mojibake strings safely."""
    raw = text or ""
    orig_score = _mojibake_score(raw)
    if orig_score == 0:
        return raw

    for src_enc in ("latin-1", "cp1252"):
        try:
            candidate = raw.encode(src_enc).decode("utf-8")
            if _mojibake_score(candidate) < orig_score:
                return candidate
        except (UnicodeEncodeError, UnicodeDecodeError):
            continue
    return raw


def _format_token(tok: str, *, is_first: bool, force_case: bool) -> str:
    m = re.match(r"^([\(\[\"\']*?)([^\(\[\"\'\)\]]+?)([\)\],.;:!?\"\']*)$", tok)
    if not m:
        return tok
    lead, core, trail = m.groups()
    up = core.upper()
    low = core.lower()
    if up in _PRESERVE_UPPER:
        return f"{lead}{up}{trail}"
    if not is_first and low in _LOWER_CONNECTORS:
        return f"{lead}{low}{trail}"
    if force_case:
        # Handle hyphenated words like M-TP or Lo-Fi
        if "-" in core and len(core) <= 5 and core.isupper():
            return f"{lead}{up}{trail}"
        return f"{lead}{core[:1].upper()}{core[1:].lower()}{trail}"
    return f"{lead}{core}{trail}"


def smart_title_case(text: str) -> str:
    """Normalize whitespace, preserve acronyms/VIP/DJ, and fix ALL-CAPS or all-lower tags."""
    cleaned = _SPACE_RE.sub(" ", (text or "").strip())
    if not cleaned:
        return ""
    alpha_chars = [c for c in cleaned if c.isalpha()]
    is_all_upper = len(alpha_chars) >= 4 and all(c.isupper() for c in alpha_chars)
    is_all_lower = len(alpha_chars) >= 4 and all(c.islower() for c in alpha_chars)
    force_case = is_all_upper or is_all_lower

    tokens = cleaned.split(" ")
    out = [_format_token(tok, is_first=(idx == 0), force_case=force_case) for idx, tok in enumerate(tokens)]
    return " ".join(out)


def normalize_track_metadata(source: Path, raw_tags: dict[str, str] | None = None) -> dict[str, str]:
    """Repair mojibake and normalize title/artist/album metadata tags."""
    low = {str(k).lower(): fix_mojibake(str(v)) for k, v in (raw_tags or {}).items() if v}
    inferred = smart_meta.infer_clean_tags(source, low)
    out: dict[str, str] = {}
    for key in ("title", "artist", "album"):
        val = low.get(key) or inferred.get(key) or ""
        fixed = smart_title_case(fix_mojibake(val))
        if fixed:
            out[key] = fixed
    return out


def apply_tag_fix_in_place(path: Path, ffmpeg: str | None = None) -> tuple[bool, dict[str, str]]:
    """Remux audio file losslessly with repaired & normalized metadata tags."""
    ff = ffmpeg or shutil.which("ffmpeg")
    if not ff:
        return False, {}
    src = Path(path).expanduser().resolve()
    if not src.is_file():
        return False, {}

    raw_tags: dict[str, str] = {}
    try:
        from audio_metrics import inspect_audio

        info = inspect_audio(src)
        if isinstance(info.get("tags"), dict):
            raw_tags = info["tags"]
    except Exception:
        pass

    cleaned = normalize_track_metadata(src, raw_tags=raw_tags)
    if not cleaned:
        return False, {}

    tmp = src.with_name(f"._tagfix_{src.name}")
    cmd = [
        ff, "-hide_banner", "-nostdin", "-y", "-v", "error",
        "-i", str(src),
        "-map", "0",
        "-c", "copy",
        "-map_metadata", "0",
    ]
    for k, v in cleaned.items():
        cmd += ["-metadata", f"{k}={v}"]
    cmd.append(str(tmp))

    res = subprocess.run(cmd, capture_output=True, creationflags=_SUBPROCESS_FLAGS)
    if res.returncode == 0 and tmp.is_file() and tmp.stat().st_size > 0:
        tmp.replace(src)
        return True, cleaned
    tmp.unlink(missing_ok=True)
    return False, {}
