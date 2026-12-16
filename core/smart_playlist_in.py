"""M3U / M3U8 / PLS playlist parser resolving local audio paths safely."""

from __future__ import annotations

from pathlib import Path
import re
import urllib.parse

PLAYLIST_EXTENSIONS = frozenset({".m3u", ".m3u8", ".pls"})
_PLS_FILE_RE = re.compile(r"^\s*File(\d+)\s*=\s*(.+)$", re.I)


def _read_playlist_text(path: Path) -> str:
    for enc in ("utf-8-sig", "utf-8", "cp1252", "latin-1"):
        try:
            return path.read_text(encoding=enc)
        except UnicodeDecodeError:
            continue
    return path.read_text(encoding="utf-8", errors="replace")


def _resolve_entry(raw_item: str, base_dir: Path) -> Path | None:
    item = (raw_item or "").strip().strip('"').strip("'")
    if not item:
        return None
    low = item.lower()
    if low.startswith(("http://", "https://", "rtsp://", "mms://")):
        return None
    if low.startswith("file://"):
        parsed = urllib.parse.urlparse(item)
        path_part = urllib.parse.unquote(parsed.path or "")
        if re.match(r"^/[A-Za-z]:", path_part):
            path_part = path_part[1:]
        cand = Path(path_part)
    else:
        cand = Path(item)
        if not cand.is_absolute():
            cand = base_dir / cand
    try:
        resolved = cand.expanduser().resolve()
        if resolved.is_file():
            return resolved
    except OSError:
        return None
    return None


def parse_playlist_file(playlist_path: Path) -> list[Path]:
    """Parse .m3u, .m3u8, or .pls into deduplicated existing local audio file Paths."""
    pl_p = Path(playlist_path).expanduser().resolve()
    if not pl_p.is_file():
        raise FileNotFoundError(pl_p)

    text = _read_playlist_text(pl_p)
    base_dir = pl_p.parent
    raw_entries: list[str] = []

    if pl_p.suffix.lower() == ".pls":
        numbered: list[tuple[int, str]] = []
        for line in text.splitlines():
            m = _PLS_FILE_RE.match(line)
            if m:
                numbered.append((int(m.group(1)), m.group(2).strip()))
        numbered.sort(key=lambda kv: kv[0])
        raw_entries = [val for _, val in numbered]
    else:
        for line in text.splitlines():
            s = line.strip()
            if not s or s.startswith("#"):
                continue
            raw_entries.append(s)

    out: list[Path] = []
    seen: set[Path] = set()
    for raw in raw_entries:
        resolved = _resolve_entry(raw, base_dir)
        if resolved is not None and resolved not in seen:
            seen.add(resolved)
            out.append(resolved)
    return out
