"""Auto HD cover art fetcher via public iTunes Search API."""

from __future__ import annotations

import json
from pathlib import Path
import re
import ssl
import urllib.parse
import urllib.request

_ARTWORK_DIM_RE = re.compile(r"\d+x\d+bb", re.I)


def upgrade_itunes_artwork_url(url: str, size: int = 1200) -> str:
    """Rewrite an iTunes artworkUrl100 URL to high-resolution <size>x<size>bb."""
    raw = (url or "").strip()
    if not raw:
        return ""
    return _ARTWORK_DIM_RE.sub(f"{int(size)}x{int(size)}bb", raw)


def fetch_itunes_cover(
    artist: str,
    title: str,
    dest_jpg: Path,
    timeout: float = 6.0,
) -> Path | None:
    """Fetch HD JPEG cover art from iTunes Search API; return dest_jpg or None on miss/error."""
    query = " ".join(part.strip() for part in (artist, title) if part and part.strip()).strip()
    if not query:
        return None

    api_url = (
        "https://itunes.apple.com/search?"
        + urllib.parse.urlencode({"term": query, "media": "music", "entity": "song", "limit": 3})
    )
    ctx = ssl.create_default_context()
    try:
        req = urllib.request.Request(api_url, headers={"User-Agent": "AudioUpsampler/1.6"})
        with urllib.request.urlopen(req, timeout=timeout, context=ctx) as resp:
            data = json.loads(resp.read().decode("utf-8", errors="replace"))
        results = data.get("results") or []
        art_url = ""
        for item in results:
            cand = str(item.get("artworkUrl100") or item.get("artworkUrl60") or "").strip()
            if cand:
                art_url = upgrade_itunes_artwork_url(cand, size=1200)
                break
        if not art_url:
            return None

        img_req = urllib.request.Request(art_url, headers={"User-Agent": "AudioUpsampler/1.6"})
        with urllib.request.urlopen(img_req, timeout=timeout, context=ctx) as img_resp:
            img_bytes = img_resp.read()
        if len(img_bytes) < 512 or not img_bytes.startswith(b"\xff\xd8\xff"):
            return None

        out_p = Path(dest_jpg)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_bytes(img_bytes)
        return out_p
    except Exception:
        return None
