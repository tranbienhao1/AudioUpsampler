"""Background watch-folder monitor with recursive scan and output-loop guard."""

from __future__ import annotations

from pathlib import Path
import re
import threading
from typing import Callable, Iterable

_IGNORE_DIR_SUFFIXES = ("_tracks", "_split", "_stems")
_OUTPUT_STEM_RE = re.compile(r"_(?:\d+Hz|smartHz)(?:_[a-z0-9_]+)?$", re.I)


class FolderWatcher:
    """Poll a directory on a daemon thread and invoke on_file_ready for new stable audio files."""

    def __init__(
        self,
        watch_dir: Path,
        extensions: Iterable[str],
        on_file_ready: Callable[[Path], None],
        poll_sec: float = 2.0,
        recursive: bool = True,
    ) -> None:
        self.watch_dir = Path(watch_dir).expanduser().resolve()
        self.extensions = frozenset(e.lower() for e in extensions)
        self.on_file_ready = on_file_ready
        self.poll_sec = max(0.5, float(poll_sec))
        self.recursive = bool(recursive)
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._seen: set[Path] = set()

    def is_running(self) -> bool:
        return self._thread is not None and self._thread.is_alive() and not self._stop_event.is_set()

    def _is_ignored_path(self, p: Path) -> bool:
        if not p.is_file() or p.suffix.lower() not in self.extensions:
            return True
        if ".part." in p.name or p.name.startswith("._"):
            return True
        if _OUTPUT_STEM_RE.search(p.stem):
            return True
        try:
            rel_parts = p.relative_to(self.watch_dir).parts[:-1]
        except ValueError:
            rel_parts = p.parts[:-1]
        for part in rel_parts:
            low = part.lower()
            if any(low.endswith(sfx) for sfx in _IGNORE_DIR_SUFFIXES):
                return True
        return False

    def _iter_audio_files(self) -> list[Path]:
        it = self.watch_dir.rglob("*") if self.recursive else self.watch_dir.iterdir()
        return sorted(p for p in it if not self._is_ignored_path(p))

    def start(self) -> None:
        if self.is_running():
            return
        if not self.watch_dir.is_dir():
            raise FileNotFoundError(self.watch_dir)
        self._seen = {p.resolve() for p in self._iter_audio_files()}
        self._stop_event.clear()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=2.0)
        self._thread = None

    def _loop(self) -> None:
        pending_sizes: dict[Path, int] = {}
        while not self._stop_event.is_set():
            try:
                for p in self._iter_audio_files():
                    if self._stop_event.is_set():
                        break
                    rp = p.resolve()
                    if rp in self._seen:
                        continue
                    try:
                        sz = p.stat().st_size
                    except OSError:
                        continue
                    if sz <= 0:
                        continue
                    prev = pending_sizes.get(rp)
                    if prev is None or prev != sz:
                        pending_sizes[rp] = sz
                    else:
                        pending_sizes.pop(rp, None)
                        self._seen.add(rp)
                        try:
                            self.on_file_ready(rp)
                        except Exception:
                            pass
            except Exception:
                pass
            self._stop_event.wait(self.poll_sec)
