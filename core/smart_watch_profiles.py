"""Multi-folder watch profiles engine with deepest-directory routing."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable, Iterable

import watch_folder

DEFAULT_WATCH_PROFILES_PATH = Path(__file__).resolve().parent.parent / "upsample_watch_profiles.json"

STARTER_WATCH_PROFILES: list[dict[str, Any]] = [
    {
        "name": "podcast_inbox",
        "watch_dir": "./watch_inbox/podcast",
        "output_dir": "./watch_out/podcast",
        "clean": "restore_pro",
        "output_format": "flac16",
        "normalize": True,
        "target_lufs": -16.0,
        "enabled": True,
    },
    {
        "name": "dj_inbox",
        "watch_dir": "./watch_inbox/dj",
        "output_dir": "./watch_out/dj",
        "clean": "auto",
        "output_format": "flac24",
        "normalize": True,
        "target_lufs": -11.0,
        "enabled": True,
    },
    {
        "name": "hires_inbox",
        "watch_dir": "./watch_inbox/hires",
        "output_dir": "./watch_out/hires",
        "clean": "master_ai",
        "output_format": "flac24",
        "normalize": False,
        "target_lufs": -14.0,
        "enabled": True,
    },
]


def load_watch_profiles(path: Path | None = None) -> list[dict[str, Any]]:
    """Load multi-folder watch profiles from JSON, returning empty list if missing/invalid."""
    target = Path(path).expanduser().resolve() if path is not None else DEFAULT_WATCH_PROFILES_PATH
    if not target.is_file():
        return []
    try:
        raw = json.loads(target.read_text(encoding="utf-8"))
        if isinstance(raw, list):
            return [dict(item) for item in raw if isinstance(item, dict)]
    except Exception:
        pass
    return []


def save_watch_profiles(profiles: list[dict[str, Any]], path: Path | None = None) -> Path:
    """Save watch profiles list atomically to JSON and return target path."""
    target = Path(path).expanduser().resolve() if path is not None else DEFAULT_WATCH_PROFILES_PATH
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(f"{target.name}.tmp")
    tmp.write_text(json.dumps(profiles, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(target)
    return target


def match_watch_profile(file_path: Path, profiles: list[dict[str, Any]]) -> dict[str, Any] | None:
    """Return the enabled watch profile whose watch_dir is the deepest ancestor of file_path."""
    fp = Path(file_path).expanduser().resolve()
    best_prof: dict[str, Any] | None = None
    best_depth = -1

    for prof in profiles:
        if not prof.get("enabled", True):
            continue
        raw_dir = str(prof.get("watch_dir") or "").strip()
        if not raw_dir:
            continue
        w_dir = Path(raw_dir).expanduser().resolve()
        if fp.is_relative_to(w_dir):
            depth = len(w_dir.parts)
            if depth > best_depth:
                best_depth = depth
                best_prof = dict(prof)
    return best_prof


class MultiFolderWatcher:
    """Manage multiple FolderWatcher monitors simultaneously for per-folder routing."""

    def __init__(
        self,
        profiles: list[dict[str, Any]],
        extensions: Iterable[str],
        on_match: Callable[[Path, dict[str, Any]], None],
        poll_sec: float = 2.0,
    ) -> None:
        self.profiles = [dict(p) for p in profiles if isinstance(p, dict)]
        self.extensions = frozenset(e.lower() for e in extensions)
        self.on_match = on_match
        self.poll_sec = float(poll_sec)
        self._watchers: list[watch_folder.FolderWatcher] = []

    def start_all(self) -> int:
        self.stop_all()
        started = 0
        for prof in self.profiles:
            if not prof.get("enabled", True):
                continue
            raw_dir = str(prof.get("watch_dir") or "").strip()
            if not raw_dir:
                continue
            w_dir = Path(raw_dir).expanduser().resolve()
            if not w_dir.is_dir():
                continue

            def _cb(file_p: Path, p_cfg: dict[str, Any] = dict(prof)) -> None:
                self.on_match(file_p, p_cfg)

            fw = watch_folder.FolderWatcher(w_dir, self.extensions, _cb, poll_sec=self.poll_sec)
            fw.start()
            self._watchers.append(fw)
            started += 1
        return started

    def stop_all(self) -> None:
        for fw in self._watchers:
            try:
                fw.stop()
            except Exception:
                pass
        self._watchers.clear()

    def active_count(self) -> int:
        return sum(1 for fw in self._watchers if fw.is_running())
