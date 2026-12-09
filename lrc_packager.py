"""LRCLIB lyrics fetcher (ported from tranxuanthang/lrcget) & RAR packager (Audio + Lyrics + Cover)."""

from __future__ import annotations

import json
import os
import re
import shutil
import ssl
import subprocess
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request
import zipfile
from pathlib import Path
from typing import Any

_SUBPROCESS_FLAGS = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
_LRCLIB_BASE = "https://lrclib.net"
_USER_AGENT = "AudioUpsampler v1.6.0 (https://github.com/tranbienhao1/AudioUpsampler)"
_INVALID_WIN_CHARS = re.compile(r'[<>:"/\\|?*\x00-\x1f]')
_TITLE_NOISE_RE = re.compile(
    r"\s*(?:\(|\[)(?:official\s*(?:music\s*)?(?:video|mv|audio|visualizer|lyric\s*video)|"
    r"lyrics?|audio|mv|hd|4k|8k|remastered?|live|explicit|clean|prod\.?[^\)\]]*)(?:\)|\])",
    re.IGNORECASE,
)
_PIPE_NOISE_RE = re.compile(r"\s*\|.*$")
_PAREN_FEAT_RE = re.compile(r"\s*[\(\[]\s*(?:feat\.?|ft\.?|featuring)\b[^\)\]]*[\)\]]", re.IGNORECASE)
_FEAT_SPLIT_RE = re.compile(r"\s+(?:feat\.?|ft\.?|featuring|with)\s+|\s*[,;&/]\s*|\s+[xX×]\s+")
_HAS_FEAT_RE = re.compile(r"\b(?:feat\.?|ft\.?|featuring)\b", re.IGNORECASE)


def sanitize_name(text: str) -> str:
    """Sanitize a string into a safe Windows file/folder name."""
    cleaned = _INVALID_WIN_CHARS.sub(" ", (text or "").strip())
    cleaned = re.sub(r"\s+", " ", cleaned).strip(" .")
    return cleaned or "Unknown Track"


def extract_main_artist(raw_artist: str) -> str:
    """Extract the primary artist name from metadata strings."""
    s = (raw_artist or "").strip()
    if s.endswith(" - Topic"):
        s = s[:-8].strip()
    s = _PAREN_FEAT_RE.sub("", s).strip()
    if not s:
        return ""
    parts = _FEAT_SPLIT_RE.split(s, maxsplit=1)
    return parts[0].strip() if parts and parts[0].strip() else s


def clean_track_title(raw_title: str) -> str:
    """Strip common YouTube/video suffixes like (Official MV), [Lyrics], | ... from track title."""
    s = _PIPE_NOISE_RE.sub("", (raw_title or "").strip())
    while True:
        nxt = _TITLE_NOISE_RE.sub("", s).strip()
        if nxt == s:
            break
        s = nxt
    return re.sub(r"\s+", " ", s).strip()


def _probe_tags(path: Path, ffprobe: str) -> tuple[dict[str, str], float]:
    """Read normalized lowercase metadata tags and duration from an audio file via ffprobe."""
    cmd = [
        ffprobe, "-v", "error",
        "-show_entries", "format=duration:format_tags:stream_tags",
        "-of", "json",
        str(path),
    ]
    res = subprocess.run(
        cmd, capture_output=True, text=True, encoding="utf-8", errors="replace",
        creationflags=_SUBPROCESS_FLAGS,
    )
    if res.returncode or not res.stdout:
        return {}, 0.0
    try:
        data = json.loads(res.stdout)
    except json.JSONDecodeError:
        return {}, 0.0
    fmt = data.get("format") or {}
    tags: dict[str, str] = {}
    for k, v in (fmt.get("tags") or {}).items():
        if v is not None and str(v).strip():
            tags[str(k).lower()] = str(v).strip()
    for st in data.get("streams") or []:
        for k, v in (st.get("tags") or {}).items():
            kl = str(k).lower()
            if kl not in tags and v is not None and str(v).strip():
                tags[kl] = str(v).strip()
    try:
        dur = float(fmt.get("duration") or 0.0)
    except (TypeError, ValueError):
        dur = 0.0
    return tags, dur


def extract_track_metadata(audio_path: Path, source_path: Path | None = None) -> dict[str, Any]:
    """Resolve clean title, main artist, album, duration, and '<Title> - <Main Artist>' package name."""
    ffprobe = shutil.which("ffprobe")
    tags: dict[str, str] = {}
    dur = 0.0
    if ffprobe:
        tags, dur = _probe_tags(audio_path, ffprobe)
        if source_path is not None and source_path.is_file() and source_path != audio_path:
            src_tags, src_dur = _probe_tags(source_path, ffprobe)
            for k, v in src_tags.items():
                tags.setdefault(k, v)
            if dur <= 0.0:
                dur = src_dur

    raw_title = tags.get("title") or (source_path.stem if source_path is not None else audio_path.stem)
    raw_artist = tags.get("artist") or tags.get("album_artist") or tags.get("uploader") or ""
    album = tags.get("album") or ""

    # If video title has "Title - Artist (ft. ...)" or "Artist - Title", split cleanly
    cleaned_title = clean_track_title(raw_title)
    if " - " in cleaned_title:
        left, right = cleaned_title.split(" - ", 1)
        left_s, right_s = left.strip(), right.strip()
        up_artist = extract_main_artist(raw_artist).lower()
        if not raw_artist or (up_artist and up_artist in left_s.lower()):
            raw_artist = left_s
            cleaned_title = clean_track_title(right_s)
        elif up_artist and up_artist in right_s.lower():
            cleaned_title = clean_track_title(left_s)
        elif _HAS_FEAT_RE.search(right_s) or re.search(r"\s+[xX×]\s+", right_s) or (left_s.isupper() and not right_s.isupper()):
            cleaned_title = clean_track_title(left_s)
            raw_artist = right_s
        else:
            raw_artist = left_s
            cleaned_title = clean_track_title(right_s)

    main_artist = extract_main_artist(raw_artist)
    if main_artist:
        pkg_name = sanitize_name(f"{cleaned_title} - {main_artist}")
    else:
        pkg_name = sanitize_name(cleaned_title)

    return {
        "title": cleaned_title or audio_path.stem,
        "artist": main_artist,
        "album": album,
        "duration": dur,
        "package_name": pkg_name,
    }


def _lrclib_get(path: str, params: dict[str, str]) -> Any:
    """Perform GET request against lrclib.net with Batch retry policy (429/5xx)."""
    qs = urllib.parse.urlencode(params)
    url = f"{_LRCLIB_BASE}{path}?{qs}"
    ctx = ssl.create_default_context()
    headers = {
        "User-Agent": _USER_AGENT,
        "Accept": "application/json",
    }
    for attempt in range(4):
        req = urllib.request.Request(url, headers=headers, method="GET")
        try:
            with urllib.request.urlopen(req, timeout=10, context=ctx) as resp:
                raw = resp.read().decode("utf-8", errors="replace")
                return json.loads(raw) if raw else None
        except urllib.error.HTTPError as exc:
            if exc.code in (400, 404):
                return None
            if exc.code in (429, 500, 502, 503, 504) and attempt < 3:
                ra = exc.headers.get("Retry-After") if exc.headers else None
                try:
                    delay = min(3.0, max(0.3, float(ra))) if ra else min(2.0, 0.4 * (attempt + 1))
                except ValueError:
                    delay = 0.6
                time.sleep(delay)
                continue
            return None
        except Exception:
            if attempt < 2:
                time.sleep(0.4)
                continue
            return None
    return None


def _score_candidate(rec: dict[str, Any], title: str, artist: str, duration: float) -> float:
    """Rank LRCLIB search candidates by synced lyrics availability, duration match, and text match."""
    score = 0.0
    if rec.get("syncedLyrics"):
        score += 100.0
    elif rec.get("plainLyrics"):
        score += 40.0
    else:
        return -1e9
    r_dur = float(rec.get("duration") or 0.0)
    if duration > 0.0 and r_dur > 0.0:
        diff = abs(r_dur - duration)
        score -= diff * 1.5
        if diff <= 3.0:
            score += 20.0
    t_l = (rec.get("trackName") or "").lower()
    a_l = (rec.get("artistName") or "").lower()
    if title.lower() in t_l or t_l in title.lower():
        score += 15.0
    if artist and (artist.lower() in a_l or a_l in artist.lower()):
        score += 15.0
    return score


def fetch_lrclib_lyrics(
    title: str,
    artist: str,
    album: str = "",
    duration: float = 0.0,
) -> tuple[str | None, str | None, dict[str, Any] | None]:
    """Fetch synced (.lrc) and plain lyrics from LRCLIB (/api/get with /api/search fallback)."""
    t = (title or "").strip()
    a = (artist or "").strip()
    if not t:
        return None, None, None

    if a:
        params: dict[str, str] = {"track_name": t, "artist_name": a}
        if album.strip():
            params["album_name"] = album.strip()
        rounded = round(duration)
        if 1 <= rounded <= 3600:
            params["duration"] = str(rounded)
        exact = _lrclib_get("/api/get", params)
        if isinstance(exact, dict) and (exact.get("syncedLyrics") or exact.get("plainLyrics")):
            return exact.get("syncedLyrics"), exact.get("plainLyrics"), exact

    search_queries: list[dict[str, str]] = []
    if a:
        search_queries.append({"track_name": t, "artist_name": a})
        search_queries.append({"q": f"{t} {a}"})
    search_queries.append({"q": t})

    best: dict[str, Any] | None = None
    best_score = -1e8
    for sq in search_queries:
        res = _lrclib_get("/api/search", sq)
        if isinstance(res, list) and res:
            for item in res:
                if not isinstance(item, dict):
                    continue
                sc = _score_candidate(item, t, a, duration)
                if sc > best_score:
                    best_score = sc
                    best = item
            if best is not None and best.get("syncedLyrics"):
                break
    if best is None:
        return None, None, None
    return best.get("syncedLyrics"), best.get("plainLyrics"), best


_SUB_TIME_RE = re.compile(
    r"(?:(\d+):)?(\d{1,2}):(\d{2})[,.](\d{1,3})\s*-->\s*(?:(\d+):)?(\d{1,2}):(\d{2})[,.](\d{1,3})"
)
_HTML_TAG_RE = re.compile(r"<[^>]+>")


def _sub_to_lrc_text(sub_path: Path) -> str | None:
    """Convert an .srt or .vtt subtitle file into clean timestamped LRC lyrics."""
    raw = sub_path.read_text(encoding="utf-8", errors="replace").replace("\r\n", "\n").replace("\r", "\n")
    lrc_lines: list[str] = []
    last_text = ""
    blocks = re.split(r"\n\s*\n", raw)
    for blk in blocks:
        lines = [ln.strip() for ln in blk.split("\n") if ln.strip()]
        if not lines:
            continue
        ts_idx = -1
        ts_match = None
        for idx, ln in enumerate(lines):
            m = _SUB_TIME_RE.search(ln)
            if m:
                ts_idx = idx
                ts_match = m
                break
        if ts_match is None:
            continue
        h = int(ts_match.group(1) or 0)
        mn = int(ts_match.group(2)) + h * 60
        sec = int(ts_match.group(3))
        ms_raw = ts_match.group(4).ljust(3, "0")[:2]
        text_parts = []
        for ln in lines[ts_idx + 1 :]:
            cleaned = _HTML_TAG_RE.sub("", ln).strip()
            if cleaned:
                text_parts.append(cleaned)
        lyric_line = re.sub(r"\s+", " ", " ".join(text_parts)).strip()
        if not lyric_line or lyric_line == last_text:
            continue
        last_text = lyric_line
        lrc_lines.append(f"[{mn:02d}:{sec:02d}.{ms_raw}] {lyric_line}")
    return "\n".join(lrc_lines) if lrc_lines else None


def find_sidecar_sub_lrc(source_path: Path | None) -> tuple[str | None, list[Path]]:
    """Find YouTube sidecar .srt/.vtt subtitles alongside source_path and convert best one to LRC."""
    if source_path is None:
        return None, []
    parent = source_path.parent
    if not parent.is_dir():
        return None, []
    prefix = f"{source_path.stem}."
    found = [
        p for p in parent.iterdir()
        if p.is_file() and p.name.startswith(prefix) and p.suffix.lower() in {".srt", ".vtt"}
    ]
    if not found:
        return None, []
    lang_rank = {"vi-orig": 0, "vi": 1, "en-orig": 2, "en": 3}

    def _rank(p: Path) -> tuple[int, int]:
        mid = p.stem[len(prefix) :].lower()
        return (lang_rank.get(mid, 9), 0 if p.suffix.lower() == ".srt" else 1)

    for sub_p in sorted(found, key=_rank):
        lrc = _sub_to_lrc_text(sub_p)
        if lrc:
            return lrc, found
    return None, found


def find_rar_exe() -> str | None:
    """Locate WinRAR's Rar.exe CLI executable on Windows."""
    exe = shutil.which("rar")
    if exe:
        return exe
    for cand in (
        r"C:\Program Files\WinRAR\Rar.exe",
        r"C:\Program Files (x86)\WinRAR\Rar.exe",
    ):
        if Path(cand).is_file():
            return cand
    return None


def extract_cover_jpg(audio_path: Path, dest_jpg: Path, ffmpeg: str) -> bool:
    """Extract embedded cover art stream to cover.jpg (copying JPEG or encoding PNG/WebP to 4:4:4 JPEG)."""
    if not audio_path.is_file():
        return False
    cmd_copy = [
        ffmpeg, "-hide_banner", "-nostdin", "-y", "-v", "error",
        "-i", str(audio_path), "-map", "0:v:0", "-frames:v", "1", "-c:v", "copy", str(dest_jpg),
    ]
    r1 = subprocess.run(cmd_copy, capture_output=True, creationflags=_SUBPROCESS_FLAGS)
    if r1.returncode == 0 and dest_jpg.is_file() and dest_jpg.stat().st_size > 0:
        return True
    cmd_enc = [
        ffmpeg, "-hide_banner", "-nostdin", "-y", "-v", "error",
        "-i", str(audio_path), "-map", "0:v:0", "-frames:v", "1", "-pix_fmt", "yuvj444p", "-q:v", "2", str(dest_jpg),
    ]
    r2 = subprocess.run(cmd_enc, capture_output=True, creationflags=_SUBPROCESS_FLAGS)
    return r2.returncode == 0 and dest_jpg.is_file() and dest_jpg.stat().st_size > 0


def prefetch_track_lyrics(
    source_path: Path,
) -> tuple[dict[str, Any], str | None, str | None, dict[str, Any] | None]:
    """Extract metadata and fetch LRCLIB lyrics in parallel during FFmpeg encode."""
    meta = extract_track_metadata(source_path, source_path=source_path)
    synced: str | None = None
    plain: str | None = None
    rec: dict[str, Any] | None = None
    try:
        synced, plain, rec = fetch_lrclib_lyrics(
            meta["title"], meta["artist"], meta["album"], float(meta["duration"] or 0.0)
        )
    except Exception:
        pass
    return meta, synced, plain, rec


def package_track_to_rar(
    audio_path: Path,
    output_dir: Path,
    *,
    source_path: Path | None = None,
    overwrite: bool = False,
    prefetched: tuple[dict[str, Any], str | None, str | None, dict[str, Any] | None] | None = None,
) -> tuple[Path, str]:
    """Package upsampled audio + LRCLIB lyrics (.lrc/.txt) + cover.jpg into '<Title> - <Main Artist>.rar'."""
    if prefetched is not None:
        meta, synced, plain, rec = prefetched
    else:
        meta = extract_track_metadata(audio_path, source_path=source_path)
        synced, plain, rec = None, None, None
        try:
            synced, plain, rec = fetch_lrclib_lyrics(
                meta["title"], meta["artist"], meta["album"], float(meta["duration"] or 0.0)
            )
        except Exception:
            pass

    pkg_name: str = meta["package_name"]
    title: str = meta["title"]
    artist: str = meta["artist"]
    yt_sub_lrc: str | None = None
    sub_files: list[Path] = []
    if rec and not artist and rec.get("artistName"):
        artist = extract_main_artist(str(rec["artistName"]))
        clean_t = clean_track_title(str(rec.get("trackName") or title))
        pkg_name = sanitize_name(f"{clean_t} - {artist}")

    if not synced and not plain:
        yt_sub_lrc, sub_files = find_sidecar_sub_lrc(source_path)

    rar_exe = find_rar_exe()
    ext = ".rar" if rar_exe else ".zip"
    output_dir.mkdir(parents=True, exist_ok=True)
    archive_path = output_dir / f"{pkg_name}{ext}"
    if archive_path.exists() and not overwrite:
        idx = 2
        while (output_dir / f"{pkg_name} ({idx}){ext}").exists():
            idx += 1
        archive_path = output_dir / f"{pkg_name} ({idx}){ext}"

    ffmpeg = shutil.which("ffmpeg")
    parts_tag: list[str] = []
    with tempfile.TemporaryDirectory(prefix="pkg_rar_") as td:
        stage_root = Path(td)
        inner_dir = stage_root / pkg_name
        inner_dir.mkdir(parents=True, exist_ok=True)

        dest_audio = inner_dir / f"{pkg_name}{audio_path.suffix.lower()}"
        shutil.copy2(audio_path, dest_audio)

        if synced and synced.strip():
            (inner_dir / f"{pkg_name}.lrc").write_text(synced, encoding="utf-8")
            parts_tag.append("lrc")
        elif plain and plain.strip():
            (inner_dir / f"{pkg_name}.txt").write_text(plain, encoding="utf-8")
            parts_tag.append("txt")
        elif yt_sub_lrc and yt_sub_lrc.strip():
            (inner_dir / f"{pkg_name}.lrc").write_text(yt_sub_lrc, encoding="utf-8")
            parts_tag.append("lrc-yt")

        cover_ok = False
        if ffmpeg:
            cover_jpg = inner_dir / "cover.jpg"
            cover_ok = extract_cover_jpg(audio_path, cover_jpg, ffmpeg)
            if not cover_ok and source_path is not None and source_path.is_file():
                cover_ok = extract_cover_jpg(source_path, cover_jpg, ffmpeg)
            if cover_ok:
                parts_tag.append("cover")
            else:
                cover_jpg.unlink(missing_ok=True)

        if rar_exe:
            rar_mode = "-m0" if audio_path.suffix.lower() in {".flac", ".m4a", ".opus", ".mp3"} else "-m3"
            cmd = [rar_exe, "a", "-r", rar_mode, "-idq", "-o+", str(archive_path), pkg_name]
            res = subprocess.run(
                cmd, cwd=str(stage_root), capture_output=True, text=True,
                encoding="utf-8", errors="replace", creationflags=_SUBPROCESS_FLAGS,
            )
            if res.returncode or not archive_path.is_file() or archive_path.stat().st_size == 0:
                raise RuntimeError(res.stderr.strip() or res.stdout.strip() or "Rar.exe đóng gói thất bại")
        else:
            with zipfile.ZipFile(archive_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
                for p in sorted(inner_dir.rglob("*")):
                    if p.is_file():
                        zf.write(p, arcname=str(p.relative_to(stage_root)).replace("\\", "/"))

    if archive_path.is_file() and archive_path.stat().st_size > 0:
        audio_path.unlink(missing_ok=True)
        for sf in sub_files:
            sf.unlink(missing_ok=True)

    tag_label = "+".join(parts_tag) if parts_tag else "audio"
    kind_label = "RAR" if rar_exe else "ZIP"
    return archive_path, f"{kind_label}({tag_label})"
