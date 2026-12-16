"""Multi-format music inventory scanner & exporter (CSV, Markdown, JSON)."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any, Callable

import smart_meta

_AUDIO_EXTS = frozenset({
    ".mp3", ".wav", ".flac", ".m4a", ".aac", ".ogg", ".opus", ".webm", ".wma", ".alac", ".aiff", ".aif",
})
_IGNORE_DIRS = frozenset({"_quarantine", "_previews", "_originals_done", "_playlists"})


def scan_music_catalog(
    root_dir: Path,
    *,
    probe_fn: Callable[[Path], dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    """Recursively scan audio files in root_dir and return structured catalog records."""
    root = Path(root_dir).expanduser().resolve()
    if not root.is_dir():
        raise FileNotFoundError(root)

    items: list[dict[str, Any]] = []
    for p in sorted(root.rglob("*"), key=lambda x: str(x).lower()):
        if not p.is_file() or p.suffix.lower() not in _AUDIO_EXTS:
            continue
        rel_parts = p.relative_to(root).parts[:-1]
        if any(part.lower() in _IGNORE_DIRS for part in rel_parts):
            continue

        info: dict[str, Any] = {}
        if probe_fn is not None:
            info = probe_fn(p)
        else:
            try:
                from audio_metrics import inspect_audio

                info = inspect_audio(p)
            except Exception:
                info = {}

        tags = info.get("tags") if isinstance(info.get("tags"), dict) else None
        clean_t = smart_meta.infer_clean_tags(p, tags)
        album = (tags.get("album") if tags else None) or ""
        items.append({
            "rel_path": p.relative_to(root).as_posix(),
            "name": p.name,
            "ext": p.suffix.lower(),
            "size_mb": round(p.stat().st_size / (1024.0 * 1024.0), 3),
            "artist": clean_t.get("artist") or "",
            "title": clean_t.get("title") or p.stem,
            "album": str(album),
            "codec": str(info.get("codec") or p.suffix.lstrip(".")),
            "sample_rate": int(info.get("sample_rate") or 0),
            "duration_sec": round(float(info.get("duration") or 0.0), 1),
            "bit_rate": int(info.get("bit_rate") or 0),
        })
    return items


def export_music_catalog(
    items: list[dict[str, Any]],
    output_dir: Path,
    *,
    formats: tuple[str, ...] = ("csv", "md", "json"),
) -> dict[str, Path]:
    """Export scanned catalog items to CSV, Markdown, and/or JSON files."""
    out_dir = Path(output_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    written: dict[str, Path] = {}
    fmt_set = {f.lower().strip() for f in formats}

    cols = ["rel_path", "artist", "title", "album", "codec", "sample_rate", "bit_rate", "duration_sec", "size_mb"]
    if "csv" in fmt_set:
        csv_p = out_dir / "catalog.csv"
        with open(csv_p, "w", encoding="utf-8-sig", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=cols)
            w.writeheader()
            for it in items:
                w.writerow({c: it.get(c, "") for c in cols})
        written["csv"] = csv_p

    if "md" in fmt_set:
        md_p = out_dir / "CATALOG.md"
        total_mb = sum(float(it.get("size_mb") or 0.0) for it in items)
        lines = [
            "# Danh mục Kho Nhạc",
            "",
            f"- Tổng số bài: **{len(items)}**",
            f"- Tổng dung lượng: **{total_mb:.2f} MB**",
            "",
            "| # | Nghệ sĩ | Tên bài | Định dạng | Rate | Dung lượng |",
            "|---|---|---|---|---|---|",
        ]
        for idx, it in enumerate(items, 1):
            a = str(it.get("artist") or "-").replace("|", "/")
            t = str(it.get("title") or it.get("name") or "").replace("|", "/")
            c = str(it.get("codec") or "")
            sr = f"{int(it.get('sample_rate') or 0)} Hz" if it.get("sample_rate") else "-"
            sz = f"{float(it.get('size_mb') or 0.0):.2f} MB"
            lines.append(f"| {idx} | {a} | {t} | {c} | {sr} | {sz} |")
        md_p.write_text("\n".join(lines) + "\n", encoding="utf-8")
        written["md"] = md_p

    if "json" in fmt_set:
        js_p = out_dir / "catalog.json"
        js_p.write_text(json.dumps({"count": len(items), "items": items}, ensure_ascii=False, indent=2), encoding="utf-8")
        written["json"] = js_p

    return written
