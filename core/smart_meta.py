"""Smart metadata cleaner and fast SHA-1 content deduplication helper."""

from __future__ import annotations

import hashlib
from pathlib import Path
import re

_JUNK_PAREN_RE = re.compile(
    r"\s*[\(\[]"
    r"(?:official\s*(?:music\s*)?(?:video|audio|lyric\s*video|visualizer|mv|hd|4k)|"
    r"lyrics?|lyric\s*video|audio\s*only|hd|4k|hq|320\s*kbps|128\s*kbps|256\s*kbps|"
    r"mv|visualizer|full\s*hd|copyright\s*free\s*music|ncs\s*release)"
    r"[\)\]]",
    re.I,
)
_PIPE_TAIL_RE = re.compile(r"\s*[|｜]\s*(?:ncs|electronic|pop|music|copyright\s*free).*$", re.I)
_MULTI_SPACE_RE = re.compile(r"\s{2,}")
_ILLEGAL_WIN_RE = re.compile(r'[<>:"/\\|?*\x00-\x1f]+')
_INVISIBLE_UNI_RE = re.compile(r"[\u115f\u1160\u200b-\u200f\u202a-\u202e\u2060-\u206f\u2800\u3164\ufeff\uffa0]+")
_FEAT_SPLIT_RE = re.compile(r"\s*(?:feat\.?|ft\.?|featuring|x\s+|&|,)\s*.*$", re.I)


def clean_media_title(raw: str) -> str:
    """Strip common YouTube/download noise tokens while keeping featured artists and remix tags."""
    txt = (raw or "").strip()
    if not txt:
        return ""
    txt = _PIPE_TAIL_RE.sub("", txt)
    txt = _JUNK_PAREN_RE.sub("", txt)
    txt = _MULTI_SPACE_RE.sub(" ", txt).strip(" -–—|｜")
    return txt


def infer_clean_tags(source: Path, existing_tags: dict[str, str] | None = None) -> dict[str, str]:
    """Infer cleaned 'title' and 'artist' metadata from tags or 'Artist - Title' filename."""
    tags = {str(k).lower(): str(v).strip() for k, v in (existing_tags or {}).items() if v}
    raw_title = tags.get("title", "")
    raw_artist = tags.get("artist", "")

    if not raw_title:
        stem = clean_media_title(source.stem)
        for sep in (" - ", " — ", " – "):
            if sep in stem:
                left, right = stem.split(sep, 1)
                if not raw_artist and left.strip():
                    raw_artist = left.strip()
                raw_title = right.strip()
                break
        if not raw_title:
            raw_title = stem

    out: dict[str, str] = {}
    clean_t = clean_media_title(raw_title)
    if clean_t:
        out["title"] = clean_t
    if raw_artist:
        clean_a = _MULTI_SPACE_RE.sub(" ", raw_artist).strip(" -–—")
        if clean_a:
            out["artist"] = clean_a
    return out


def quick_content_fingerprint(path: Path) -> str:
    """Return fast SHA-1 fingerprint from (size, head 64KB, tail 64KB) for duplicate queue detection."""
    st = path.stat()
    h = hashlib.sha1()
    h.update(str(st.st_size).encode("ascii"))
    chunk_sz = 65536
    with open(path, "rb") as fh:
        h.update(fh.read(chunk_sz))
        if st.st_size > chunk_sz:
            fh.seek(max(0, st.st_size - chunk_sz))
            h.update(fh.read(chunk_sz))
    return h.hexdigest()


def sanitize_filename_part(text: str, max_len: int = 120) -> str:
    """Strip invisible Unicode and Windows-illegal filename characters."""
    cleaned = _INVISIBLE_UNI_RE.sub("", text or "")
    cleaned = _ILLEGAL_WIN_RE.sub(" ", cleaned)
    cleaned = _MULTI_SPACE_RE.sub(" ", cleaned).strip(" .-_")
    if max_len > 0 and len(cleaned) > max_len:
        cleaned = cleaned[:max_len].rstrip(" .-_")
    return cleaned


def clean_output_stem(raw_stem: str) -> str:
    """Clean YouTube/download junk and illegal chars from a file stem for output naming."""
    cleaned = sanitize_filename_part(clean_media_title(raw_stem))
    if cleaned:
        return cleaned
    fallback = sanitize_filename_part(raw_stem)
    return fallback or "audio_output"


def infer_artist_folder(source: Path, existing_tags: dict[str, str] | None = None) -> str:
    """Extract primary artist folder name from tags or filename, stripping featured credits."""
    tags = infer_clean_tags(source, existing_tags)
    artist = tags.get("artist", "").strip()
    if not artist:
        return ""
    primary = _FEAT_SPLIT_RE.split(artist, maxsplit=1)[0].strip()
    candidate = primary if primary else artist
    return sanitize_filename_part(candidate, max_len=64)
