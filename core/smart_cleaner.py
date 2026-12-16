"""Library junk scanner & cleaner (.part.*, 0-byte audio, OS junk, empty folders)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

_OS_JUNK_NAMES = frozenset({"thumbs.db", ".ds_store", "desktop.ini"})
_AUDIO_EXTS = frozenset({
    ".mp3", ".wav", ".flac", ".m4a", ".aac", ".ogg", ".opus", ".webm", ".wma", ".alac", ".aiff", ".aif",
})


def scan_library_junk(root_dir: Path) -> dict[str, Any]:
    """Scan root_dir for stale temp files, 0-byte audio files, OS junk, and empty directories."""
    root = Path(root_dir).expanduser().resolve()
    if not root.is_dir():
        raise FileNotFoundError(root)

    temp_files: list[Path] = []
    zero_byte_audio: list[Path] = []
    os_junk: list[Path] = []
    empty_dirs: list[Path] = []

    for p in sorted(root.rglob("*"), key=lambda x: str(x).lower()):
        if p.is_file():
            name = p.name
            low = name.lower()
            if ".part." in name or name.startswith("._heal_") or name.startswith("._tagfix_") or name.startswith("._"):
                temp_files.append(p)
            elif low in _OS_JUNK_NAMES:
                os_junk.append(p)
            elif p.suffix.lower() in _AUDIO_EXTS:
                try:
                    if p.stat().st_size == 0:
                        zero_byte_audio.append(p)
                except OSError:
                    pass

    all_dirs = sorted(
        (d for d in root.rglob("*") if d.is_dir()),
        key=lambda x: len(x.parts),
        reverse=True,
    )
    removed_set: set[Path] = set()
    junk_file_set = set(temp_files) | set(zero_byte_audio) | set(os_junk)
    for d in all_dirs:
        try:
            children = list(d.iterdir())
        except OSError:
            continue
        remaining = [c for c in children if c not in junk_file_set and c not in removed_set]
        if not remaining:
            empty_dirs.append(d)
            removed_set.add(d)

    summary = (
        f"Quét rác thư viện: {len(temp_files)} tệp tạm, {len(zero_byte_audio)} audio 0-byte, "
        f"{len(os_junk)} rác OS, {len(empty_dirs)} thư mục rỗng."
    )
    return {
        "root": root,
        "temp_files": temp_files,
        "zero_byte_audio": zero_byte_audio,
        "os_junk": os_junk,
        "empty_dirs": empty_dirs,
        "summary": summary,
    }


def clean_library_junk(scan_result: dict[str, Any], *, dry_run: bool = True) -> dict[str, int]:
    """Remove scanned junk files and empty folders (or preview counts when dry_run=True)."""
    files_to_drop = (
        list(scan_result.get("temp_files") or [])
        + list(scan_result.get("zero_byte_audio") or [])
        + list(scan_result.get("os_junk") or [])
    )
    dirs_to_drop = sorted(
        list(scan_result.get("empty_dirs") or []),
        key=lambda p: len(Path(p).parts),
        reverse=True,
    )
    if dry_run:
        return {
            "files_removed": len(files_to_drop),
            "dirs_removed": len(dirs_to_drop),
        }

    f_cnt = 0
    for fp in files_to_drop:
        try:
            Path(fp).unlink(missing_ok=True)
            f_cnt += 1
        except OSError:
            pass

    d_cnt = 0
    for dp in dirs_to_drop:
        try:
            Path(dp).rmdir()
            d_cnt += 1
        except OSError:
            pass

    return {
        "files_removed": f_cnt,
        "dirs_removed": d_cnt,
    }
