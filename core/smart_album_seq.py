"""Album track sequence auditor (missing/duplicate tracks) and lossless tag sequencer."""

from __future__ import annotations

import os
from pathlib import Path
import re
import shutil
import subprocess
from typing import Any

_SUBPROCESS_FLAGS = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
_AUDIO_EXTS = frozenset({
    ".mp3", ".wav", ".flac", ".m4a", ".aac", ".ogg", ".opus", ".webm", ".wma", ".alac", ".aiff", ".aif",
})
_TRACK_NUM_RE = re.compile(r"^\s*(?:cd\d+[-_\s]*)?(?:track\s*)?0?(\d{1,3})\s*[-._\s]", re.I)


def inspect_album_sequence(folder: Path) -> dict[str, Any]:
    """Audit track numbering completeness in an album directory."""
    root = Path(folder).expanduser().resolve()
    if not root.is_dir():
        raise FileNotFoundError(root)

    files = sorted(
        (p for p in root.iterdir() if p.is_file() and p.suffix.lower() in _AUDIO_EXTS),
        key=lambda x: x.name.lower(),
    )
    if not files:
        return {
            "tracks": [],
            "expected_total": 0,
            "missing_numbers": [],
            "duplicates": [],
            "unnumbered": [],
            "is_complete": True,
            "summary": "Thư mục không có tệp âm thanh nào.",
        }

    raw_nums: list[tuple[Path, int | None]] = []
    seen_counts: dict[int, int] = {}
    unnumbered: list[str] = []

    for p in files:
        m = _TRACK_NUM_RE.match(p.stem)
        if m:
            num = int(m.group(1))
            raw_nums.append((p, num))
            seen_counts[num] = seen_counts.get(num, 0) + 1
        else:
            raw_nums.append((p, None))
            unnumbered.append(p.name)

    nums_only = [n for _p, n in raw_nums if n is not None]
    expected_total = max([len(files), *(nums_only or [0])])
    missing = [i for i in range(1, expected_total + 1) if i not in seen_counts] if nums_only else []
    duplicates = sorted(n for n, c in seen_counts.items() if c > 1)

    ordered = sorted(
        raw_nums,
        key=lambda pair: (pair[1] if pair[1] is not None else 99999, pair[0].name.lower()),
    )
    tracks = [
        {
            "path": str(p),
            "name": p.name,
            "track_num": int(n if n is not None else idx),
            "total": expected_total,
        }
        for idx, (p, n) in enumerate(ordered, 1)
    ]

    is_complete = (not missing) and (not duplicates) and (not unnumbered)
    parts = [f"Album ({len(files)}/{expected_total} bài)"]
    if missing:
        parts.append(f"thiếu số {missing}")
    if duplicates:
        parts.append(f"trùng số {duplicates}")
    if unnumbered:
        parts.append(f"{len(unnumbered)} bài chưa đánh số")
    if is_complete:
        parts.append("đủ bộ hoàn chỉnh")
    summary = " | ".join(parts)

    return {
        "tracks": tracks,
        "expected_total": expected_total,
        "missing_numbers": missing,
        "duplicates": duplicates,
        "unnumbered": unnumbered,
        "is_complete": is_complete,
        "summary": summary,
    }


def apply_album_track_numbers(
    plan_tracks: list[dict[str, Any]],
    *,
    ffmpeg: str | None = None,
) -> int:
    """Losslessly write track=N/Total metadata tags across an album track list."""
    ff = ffmpeg or shutil.which("ffmpeg")
    if not ff:
        return 0

    updated = 0
    for tr in plan_tracks:
        p = Path(str(tr.get("path") or ""))
        if not p.is_file():
            continue
        t_num = int(tr.get("track_num", 1))
        total = int(tr.get("total", len(plan_tracks)))
        tmp = p.with_name(f"._seq_{p.name}")
        cmd = [
            ff, "-hide_banner", "-nostdin", "-y", "-v", "error",
            "-i", str(p),
            "-map", "0", "-c", "copy", "-map_metadata", "0",
            "-metadata", f"track={t_num}/{total}",
            str(tmp),
        ]
        res = subprocess.run(cmd, capture_output=True, creationflags=_SUBPROCESS_FLAGS)
        if res.returncode == 0 and tmp.is_file() and tmp.stat().st_size > 0:
            tmp.replace(p)
            updated += 1
        else:
            tmp.unlink(missing_ok=True)
    return updated
