"""Clean album release ZIP packager with SHA-256 verification and junk exclusion."""

from __future__ import annotations

from pathlib import Path
from typing import Any
import zipfile

import smart_manifest

_AUDIO_EXTS = frozenset({
    ".mp3", ".wav", ".flac", ".m4a", ".aac", ".ogg", ".opus", ".alac", ".aiff",
})
_KEEP_EXTS = _AUDIO_EXTS | {".jpg", ".jpeg", ".png", ".lrc", ".cue", ".m3u8"}
_KEEP_NAMES = frozenset({"batch_report.html", "checksums.sha256", "batch_manifest.json"})
_SKIP_DIRS = frozenset({"_quarantine", "_originals_done", "_previews"})


def build_release_package(
    album_dir: Path,
    dest_zip: Path | None = None,
    *,
    include_checksums: bool = True,
) -> dict[str, Any]:
    """Package deliverable audio, covers, lyrics, CUE, and SHA-256 into a clean release ZIP."""
    src_root = Path(album_dir).expanduser().resolve()
    if not src_root.is_dir():
        raise FileNotFoundError(src_root)

    out_zip = (
        Path(dest_zip).expanduser().resolve()
        if dest_zip is not None and str(dest_zip).strip()
        else (src_root.parent / f"{src_root.name}_Release.zip")
    )
    out_zip.parent.mkdir(parents=True, exist_ok=True)

    candidates: list[Path] = []
    audio_files: list[Path] = []
    has_sha_file = False

    for p in sorted(src_root.rglob("*"), key=lambda x: str(x).lower()):
        if not p.is_file():
            continue
        rel_parts = p.relative_to(src_root).parts[:-1]
        if any(part.lower() in _SKIP_DIRS for part in rel_parts):
            continue
        low_name = p.name.lower()
        if ".part." in low_name or p.name.startswith("._") or p.suffix.lower() == ".zip":
            continue
        if low_name.endswith("_spectrum_qa.png"):
            continue
        if low_name in _KEEP_NAMES or p.suffix.lower() in _KEEP_EXTS:
            candidates.append(p)
            if p.suffix.lower() in _AUDIO_EXTS:
                audio_files.append(p)
            if low_name == "checksums.sha256":
                has_sha_file = True

    included: list[str] = []
    with zipfile.ZipFile(out_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for p in candidates:
            rel_posix = p.relative_to(src_root).as_posix()
            zf.write(p, arcname=rel_posix)
            included.append(rel_posix)
        if include_checksums and audio_files and not has_sha_file:
            sha_lines = [
                f"{smart_manifest.compute_file_sha256(ap)}  {ap.relative_to(src_root).as_posix()}"
                for ap in audio_files
            ]
            zf.writestr("checksums.sha256", "\n".join(sha_lines) + "\n")
            included.append("checksums.sha256")

    sz_mb = round(out_zip.stat().st_size / (1024.0 * 1024.0), 3) if out_zip.is_file() else 0.0
    return {
        "zip_path": out_zip,
        "file_count": len(included),
        "size_mb": sz_mb,
        "included": included,
    }
