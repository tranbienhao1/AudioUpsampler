"""Smart library mirror / diff synchronizer and safe orphan pruner."""

from __future__ import annotations

from pathlib import Path
import re
from typing import Any, Iterable

_DEFAULT_AUDIO_EXTS = frozenset({
    ".mp3", ".wav", ".flac", ".m4a", ".aac", ".ogg", ".opus", ".webm", ".wma", ".alac", ".aiff", ".aif",
})
_IGNORE_DIRS = frozenset({"_quarantine", "_previews", "_originals_done", "_tracks", "_split", "_stems"})
_OUT_SUFFIX_RE = re.compile(r"_(?:\d+Hz|smartHz)(?:_[a-z0-9_]+)?$", re.I)


def _strip_output_suffix(stem: str) -> str:
    return _OUT_SUFFIX_RE.sub("", stem).lower()


def _is_ignored(p: Path, root: Path) -> bool:
    try:
        rel_parts = p.relative_to(root).parts[:-1]
    except ValueError:
        rel_parts = p.parts[:-1]
    return any(part.lower() in _IGNORE_DIRS for part in rel_parts)


def scan_library_sync(
    source_dir: Path,
    target_dir: Path,
    *,
    source_exts: Iterable[str] | None = None,
    output_exts: Iterable[str] | None = None,
) -> dict[str, Any]:
    """Compare source_dir against target_dir and classify new, updated, synced, and orphaned files."""
    src_root = Path(source_dir).expanduser().resolve()
    dst_root = Path(target_dir).expanduser().resolve()
    if not src_root.is_dir():
        raise FileNotFoundError(src_root)

    src_ext_set = frozenset(e.lower() for e in (source_exts if source_exts is not None else _DEFAULT_AUDIO_EXTS))
    dst_ext_set = frozenset(e.lower() for e in (output_exts if output_exts is not None else _DEFAULT_AUDIO_EXTS))

    src_files = sorted(
        (p for p in src_root.rglob("*") if p.is_file() and p.suffix.lower() in src_ext_set and not _is_ignored(p, src_root)),
        key=lambda x: str(x).lower(),
    )

    dst_by_rel_key: dict[str, list[Path]] = {}
    all_dst_files: list[Path] = []
    if dst_root.is_dir():
        for p in sorted(dst_root.rglob("*"), key=lambda x: str(x).lower()):
            if not p.is_file() or p.suffix.lower() not in dst_ext_set or _is_ignored(p, dst_root):
                continue
            all_dst_files.append(p)
            rel_parent = p.relative_to(dst_root).parent.as_posix().lower()
            base_stem = _strip_output_suffix(p.stem)
            key = f"{rel_parent}/{base_stem}" if rel_parent != "." else base_stem
            dst_by_rel_key.setdefault(key, []).append(p)

    new_sources: list[Path] = []
    updated_sources: list[Path] = []
    up_to_date: list[Path] = []
    matched_outputs: set[Path] = set()

    for sp in src_files:
        rel_parent = sp.relative_to(src_root).parent.as_posix().lower()
        base_stem = sp.stem.lower()
        key = f"{rel_parent}/{base_stem}" if rel_parent != "." else base_stem
        candidates = dst_by_rel_key.get(key) or []
        if not candidates:
            new_sources.append(sp)
            continue

        matched_outputs.update(candidates)
        src_mtime = sp.stat().st_mtime
        newest_dst_mtime = max(c.stat().st_mtime for c in candidates)
        if src_mtime > newest_dst_mtime + 1.0:
            updated_sources.append(sp)
        else:
            up_to_date.append(sp)

    orphaned_outputs = [p for p in all_dst_files if p not in matched_outputs]
    summary = (
        f"Đồng bộ thư viện: {len(new_sources)} bài mới, {len(updated_sources)} bài mới sửa, "
        f"{len(up_to_date)} đã đồng bộ, {len(orphaned_outputs)} tệp đích thừa."
    )
    return {
        "new_sources": new_sources,
        "updated_sources": updated_sources,
        "up_to_date": up_to_date,
        "orphaned_outputs": orphaned_outputs,
        "summary": summary,
    }


def prune_orphaned_outputs(
    orphans: list[Path],
    *,
    dry_run: bool = True,
    quarantine_root: Path | None = None,
) -> list[Path]:
    """Quarantine orphaned outputs (or preview list when dry_run=True)."""
    if dry_run:
        return [Path(p) for p in orphans if Path(p).is_file()]

    import smart_quarantine

    moved: list[Path] = []
    for raw_p in orphans:
        p = Path(raw_p)
        if p.is_file():
            moved.append(
                smart_quarantine.quarantine_failed_output(
                    p,
                    reason="SYNC_ORPHAN",
                    root_dir=quarantine_root,
                )
            )
    return moved
