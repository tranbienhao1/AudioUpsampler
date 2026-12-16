"""Auto-save & restore queued local files and YouTube URLs across restarts."""

from __future__ import annotations

import json
from pathlib import Path
import time

DEFAULT_SESSION_PATH = Path(__file__).resolve().parent.parent / "upsample_session.json"


def save_queue_session(
    files: list[Path],
    yt_urls: list[str],
    path: Path | None = None,
) -> None:
    """Persist pending queue paths and YouTube URLs atomically; remove file if both are empty."""
    target = Path(path).expanduser().resolve() if path is not None else DEFAULT_SESSION_PATH
    clean_files: list[str] = []
    seen_f: set[str] = set()
    for p in files:
        s = str(p)
        if s and s not in seen_f:
            seen_f.add(s)
            clean_files.append(s)

    clean_yt: list[str] = []
    seen_y: set[str] = set()
    for u in yt_urls:
        s = (u or "").strip()
        if s and s not in seen_y:
            seen_y.add(s)
            clean_yt.append(s)

    if not clean_files and not clean_yt:
        try:
            target.unlink(missing_ok=True)
        except OSError:
            pass
        return

    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        payload = {"files": clean_files, "yt_urls": clean_yt, "ts": round(time.time(), 3)}
        tmp = target.with_name(f"{target.name}.tmp")
        tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        tmp.replace(target)
    except Exception:
        pass


def load_queue_session(path: Path | None = None) -> tuple[list[Path], list[str]]:
    """Load saved queue files (keeping only existing files) and YouTube URLs."""
    target = Path(path).expanduser().resolve() if path is not None else DEFAULT_SESSION_PATH
    if not target.is_file():
        return [], []
    try:
        data = json.loads(target.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            return [], []
    except Exception:
        return [], []

    restored_files: list[Path] = []
    seen_f: set[Path] = set()
    for raw_p in data.get("files") or []:
        if not isinstance(raw_p, str) or not raw_p.strip():
            continue
        p = Path(raw_p)
        try:
            if p.is_file():
                rp = p.resolve()
                if rp not in seen_f:
                    seen_f.add(rp)
                    restored_files.append(p)
        except OSError:
            continue

    restored_yt: list[str] = []
    seen_y: set[str] = set()
    for raw_u in data.get("yt_urls") or []:
        if not isinstance(raw_u, str):
            continue
        u = raw_u.strip()
        if u and u not in seen_y:
            seen_y.add(u)
            restored_yt.append(u)

    return restored_files, restored_yt


def clear_queue_session(path: Path | None = None) -> None:
    """Delete saved queue session file if present."""
    target = Path(path).expanduser().resolve() if path is not None else DEFAULT_SESSION_PATH
    try:
        target.unlink(missing_ok=True)
    except OSError:
        pass
