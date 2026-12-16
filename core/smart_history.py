"""Thread-safe bounded JSON history store for cross-session YouTube & fingerprint resume."""

from __future__ import annotations

import json
from pathlib import Path
import threading
import time
from typing import Any

DEFAULT_HISTORY_PATH = Path(__file__).resolve().parent.parent / "upsample_history.json"


class SmartHistory:
    """Persist completed YouTube video IDs and file SHA-1 fingerprints across sessions."""

    def __init__(self, path: Path | None = None, max_entries: int = 2000) -> None:
        self.path = Path(path).expanduser().resolve() if path is not None else DEFAULT_HISTORY_PATH
        self.max_entries = max(50, int(max_entries))
        self._lock = threading.Lock()
        self._data: dict[str, dict[str, dict[str, Any]]] = {"yt": {}, "fp": {}}
        self._load()

    def _load(self) -> None:
        with self._lock:
            if not self.path.is_file():
                self._data = {"yt": {}, "fp": {}}
                return
            try:
                raw = json.loads(self.path.read_text(encoding="utf-8"))
                if isinstance(raw, dict):
                    yt_map = raw.get("yt") if isinstance(raw.get("yt"), dict) else {}
                    fp_map = raw.get("fp") if isinstance(raw.get("fp"), dict) else {}
                    self._data = {"yt": dict(yt_map), "fp": dict(fp_map)}
                    return
            except Exception:
                pass
            self._data = {"yt": {}, "fp": {}}

    def _save_locked(self) -> None:
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.path.with_name(f"{self.path.name}.tmp")
            tmp.write_text(json.dumps(self._data, ensure_ascii=False, indent=2), encoding="utf-8")
            tmp.replace(self.path)
        except Exception:
            pass

    def _prune_locked(self, bucket: dict[str, dict[str, Any]]) -> None:
        if len(bucket) <= self.max_entries:
            return
        ordered = sorted(bucket.items(), key=lambda kv: float((kv[1] or {}).get("ts", 0.0)))
        drop_n = len(bucket) - self.max_entries
        for k, _ in ordered[:drop_n]:
            bucket.pop(k, None)

    @staticmethod
    def _valid_output(rec: Any) -> dict[str, Any] | None:
        if not isinstance(rec, dict):
            return None
        out_str = str(rec.get("output") or "").strip()
        if not out_str:
            return None
        try:
            out_p = Path(out_str)
            if out_p.is_file() and out_p.stat().st_size > 0:
                return dict(rec)
        except OSError:
            pass
        return None

    def is_yt_done(self, url: str) -> dict[str, Any] | None:
        """Return saved record if this YouTube video ID was already processed and output exists."""
        if "/playlist" in (url or "").lower():
            return None
        import yt_download

        vid = yt_download.extract_yt_video_id(url)
        if not vid:
            return None
        with self._lock:
            return self._valid_output(self._data["yt"].get(vid))

    def is_fingerprint_done(self, fp: str) -> dict[str, Any] | None:
        """Return saved record if this content SHA-1 fingerprint was already processed and output exists."""
        key = (fp or "").strip()
        if not key:
            return None
        with self._lock:
            return self._valid_output(self._data["fp"].get(key))

    def record(
        self,
        output_path: Path,
        *,
        yt_url: str = "",
        fingerprint: str = "",
        mode: str = "",
        qa_badge: str = "",
    ) -> None:
        """Record a completed upsample output under its YouTube ID and/or SHA-1 fingerprint."""
        try:
            out_resolved = str(Path(output_path).expanduser().resolve())
        except Exception:
            out_resolved = str(output_path)

        rec = {
            "output": out_resolved,
            "mode": str(mode or ""),
            "qa": str(qa_badge or ""),
            "ts": round(time.time(), 3),
        }

        vid = ""
        if yt_url and "/playlist" not in yt_url.lower():
            import yt_download

            vid = yt_download.extract_yt_video_id(yt_url)
        fp_key = (fingerprint or "").strip()
        if not vid and not fp_key:
            return

        with self._lock:
            if vid:
                self._data["yt"][vid] = dict(rec)
                self._prune_locked(self._data["yt"])
            if fp_key:
                self._data["fp"][fp_key] = dict(rec)
                self._prune_locked(self._data["fp"])
            self._save_locked()

    def clear(self) -> None:
        with self._lock:
            self._data = {"yt": {}, "fp": {}}
            self._save_locked()

    def count(self) -> int:
        with self._lock:
            return len(self._data["yt"]) + len(self._data["fp"])


_DEFAULT_HISTORY: SmartHistory | None = None
_DEFAULT_LOCK = threading.Lock()


def get_default_history() -> SmartHistory:
    """Return lazily initialized singleton SmartHistory backed by upsample_history.json."""
    global _DEFAULT_HISTORY
    with _DEFAULT_LOCK:
        if _DEFAULT_HISTORY is None:
            _DEFAULT_HISTORY = SmartHistory()
        return _DEFAULT_HISTORY
