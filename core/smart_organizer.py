"""Library re-organizer with dry-run preview and atomic JSON undo journal."""

from __future__ import annotations

import json
from pathlib import Path
import shutil
from typing import Any

import smart_rename

_AUDIO_EXTS = frozenset({
    ".mp3", ".wav", ".flac", ".m4a", ".aac", ".ogg", ".opus", ".webm", ".wma", ".alac", ".aiff", ".aif",
})
_IGNORE_DIRS = frozenset({"_quarantine", "_previews", "_originals_done", "_playlists"})


def _unique_dest(candidate: Path, reserved: set[Path]) -> Path:
    res = candidate.resolve()
    if not res.exists() and res not in reserved:
        return res
    idx = 1
    while True:
        cand = res.with_name(f"{res.stem}_{idx}{res.suffix}").resolve()
        if not cand.exists() and cand not in reserved:
            return cand
        idx += 1


def plan_library_organization(
    source_dir: Path,
    target_dir: Path | None = None,
    *,
    template: str = "artist_album_track",
) -> list[dict[str, str]]:
    """Compute collision-safe reorganization moves for audio files in source_dir."""
    src_root = Path(source_dir).expanduser().resolve()
    if not src_root.is_dir():
        raise FileNotFoundError(src_root)
    dst_root = Path(target_dir).expanduser().resolve() if target_dir is not None else src_root

    plan: list[dict[str, str]] = []
    reserved: set[Path] = set()

    for p in sorted(src_root.rglob("*"), key=lambda x: str(x).lower()):
        if not p.is_file() or p.suffix.lower() not in _AUDIO_EXTS:
            continue
        rel_parts = p.relative_to(src_root).parts[:-1]
        if any(part.lower() in _IGNORE_DIRS for part in rel_parts):
            continue

        tags: dict[str, str] | None = None
        sr = 48000
        try:
            from audio_metrics import inspect_audio

            info = inspect_audio(p)
            sr = int(info.get("sample_rate") or 48000)
            if isinstance(info.get("tags"), dict):
                tags = info["tags"]
        except Exception:
            pass

        ext = p.suffix.lstrip(".") or "flac"
        tokens = smart_rename.extract_track_tokens(p, sample_rate=sr, output_format=ext, tags=tags)
        raw_dst = smart_rename.render_output_path(template, tokens, dst_root, ext)
        if raw_dst.resolve() == p.resolve():
            continue
        dst = _unique_dest(raw_dst, reserved)
        reserved.add(dst)
        plan.append({"src": str(p.resolve()), "dst": str(dst)})

    return plan


def apply_library_organization(
    plan: list[dict[str, str]],
    *,
    dry_run: bool = True,
    copy_mode: bool = False,
    journal_path: Path | None = None,
) -> dict[str, Any]:
    """Execute planned file moves/copies and write an undo journal when moving."""
    if dry_run:
        return {"planned": len(plan), "moved": 0, "journal": ""}

    done_moves: list[dict[str, str]] = []
    for item in plan:
        src = Path(item["src"])
        dst = Path(item["dst"])
        if not src.is_file():
            continue
        dst.parent.mkdir(parents=True, exist_ok=True)
        if copy_mode:
            shutil.copy2(str(src), str(dst))
        else:
            shutil.move(str(src), str(dst))
            done_moves.append({"src": str(src), "dst": str(dst)})

    j_str = ""
    if (not copy_mode) and done_moves and journal_path is not None:
        jp = Path(journal_path).expanduser().resolve()
        jp.parent.mkdir(parents=True, exist_ok=True)
        tmp = jp.with_name(f"{jp.name}.tmp")
        tmp.write_text(json.dumps(done_moves, ensure_ascii=False, indent=2), encoding="utf-8")
        tmp.replace(jp)
        j_str = str(jp)

    return {
        "planned": len(plan),
        "moved": len(done_moves) if not copy_mode else len(plan),
        "journal": j_str,
    }


def undo_library_organization(journal_path: Path) -> dict[str, int]:
    """Reverse file moves recorded in an organization undo journal."""
    jp = Path(journal_path).expanduser().resolve()
    if not jp.is_file():
        raise FileNotFoundError(jp)

    entries = json.loads(jp.read_text(encoding="utf-8"))
    if not isinstance(entries, list):
        raise ValueError("Tệp journal hoàn tác không hợp lệ.")

    restored = 0
    skipped = 0
    for item in reversed(entries):
        if not isinstance(item, dict):
            skipped += 1
            continue
        src = Path(str(item.get("src") or ""))
        dst = Path(str(item.get("dst") or ""))
        if dst.is_file() and not src.exists():
            src.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(dst), str(src))
            restored += 1
        else:
            skipped += 1
    return {"restored": restored, "skipped": skipped}
