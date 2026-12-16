"""Safe ZIP audio archive unpacker with Zip-Slip path traversal protection."""

from __future__ import annotations

from pathlib import Path
import shutil
from typing import Iterable
import zipfile

ARCHIVE_EXTENSIONS = frozenset({".zip"})
_DEFAULT_AUDIO_EXTS = frozenset({".mp3", ".wav", ".flac", ".m4a", ".aac", ".ogg", ".opus", ".webm", ".wma", ".alac", ".aiff", ".aif"})
_EXTRA_KEEP_EXTS = frozenset({".cue", ".jpg", ".jpeg", ".png", ".lrc"})


def unpack_audio_archive(
    archive_path: Path,
    dest_dir: Path | None = None,
    *,
    audio_exts: Iterable[str] | None = None,
) -> list[Path]:
    """Safely extract audio, CUE, cover, and LRC files from a .zip archive, returning audio/CUE paths."""
    arc = Path(archive_path).expanduser().resolve()
    if not arc.is_file():
        raise FileNotFoundError(arc)
    if not zipfile.is_zipfile(arc):
        raise ValueError(f"Tệp nén không hợp lệ: {arc.name}")

    out_dir = Path(dest_dir).expanduser().resolve() if dest_dir is not None else (arc.parent / f"{arc.stem}_unpacked")
    out_dir.mkdir(parents=True, exist_ok=True)
    dest_root = out_dir.resolve()

    audio_set = frozenset(e.lower() for e in (audio_exts if audio_exts is not None else _DEFAULT_AUDIO_EXTS))
    keep_exts = audio_set | _EXTRA_KEEP_EXTS
    return_exts = audio_set | {".cue"}

    extracted: list[Path] = []
    seen: set[Path] = set()

    with zipfile.ZipFile(arc, "r") as zf:
        for info in zf.infolist():
            if info.is_dir():
                continue
            raw_name = info.filename.replace("\\", "/")
            if not raw_name or raw_name.startswith("__MACOSX/") or "/__MACOSX/" in raw_name:
                continue
            if Path(raw_name).name.startswith("._"):
                continue

            ext = Path(raw_name).suffix.lower()
            if ext not in keep_exts:
                continue

            # Zip-Slip guard: reject any traversal outside dest_root
            if raw_name.startswith("/") or (len(raw_name) >= 2 and raw_name[1] == ":"):
                continue
            target = (dest_root / raw_name).resolve()
            if not target.is_relative_to(dest_root):
                continue

            target.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(info, "r") as src_fh, open(target, "wb") as dst_fh:
                shutil.copyfileobj(src_fh, dst_fh)

            if ext in return_exts and target not in seen:
                seen.add(target)
                extracted.append(target)

    extracted.sort(key=lambda p: str(p).lower())
    return extracted
