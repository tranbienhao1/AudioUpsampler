"""Low-quality / lossy upgrade candidate scanner and .m3u8 queue exporter."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable

_AUDIO_EXTS = frozenset({
    ".mp3", ".wav", ".flac", ".m4a", ".aac", ".ogg", ".opus", ".webm", ".wma", ".alac", ".aiff", ".aif",
})
_LOSSLESS_EXTS = frozenset({".flac", ".wav", ".alac", ".aiff"})
_IGNORE_DIRS = frozenset({"_quarantine", "_previews", "_originals_done", "_playlists"})


def scan_upgrade_candidates(
    root_dir: Path,
    *,
    min_lossy_kbps: int = 256,
    probe_fn: Callable[[Path], dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Scan root_dir for low-bitrate, low-sample-rate, or lossy files needing AI restoration."""
    root = Path(root_dir).expanduser().resolve()
    if not root.is_dir():
        raise FileNotFoundError(root)

    high: list[dict[str, Any]] = []
    medium: list[dict[str, Any]] = []
    low: list[dict[str, Any]] = []
    min_br = int(min_lossy_kbps) * 1000

    for p in sorted(root.rglob("*"), key=lambda x: str(x).lower()):
        if not p.is_file() or p.suffix.lower() not in _AUDIO_EXTS:
            continue
        rel_parts = p.relative_to(root).parts[:-1]
        if any(part.lower() in _IGNORE_DIRS for part in rel_parts):
            continue

        if probe_fn is not None:
            info = probe_fn(p)
        else:
            try:
                from audio_metrics import inspect_audio

                info = inspect_audio(p)
            except Exception:
                info = {}

        sr = int(info.get("sample_rate") or 44100)
        br = int(info.get("bit_rate") or 0)
        ch = int(info.get("channels") or 2)
        is_lossless = p.suffix.lower() in _LOSSLESS_EXTS

        if is_lossless and sr >= 44100 and ch >= 2:
            continue

        priority = ""
        reason = ""
        if (not is_lossless and 0 < br < 160000) or sr < 44100:
            priority = "HIGH"
            reason = f"Bitrate thấp ({br // 1000} kbps) / SR {sr} Hz"
            bucket = high
        elif (not is_lossless and 0 < br < min_br) or ch == 1:
            priority = "MEDIUM"
            reason = f"Lossy trung bình ({br // 1000} kbps)" if ch >= 2 else "Mono 1 kênh"
            bucket = medium
        elif not is_lossless:
            priority = "LOW"
            reason = f"Lossy ({br // 1000} kbps)" if br else "Lossy source"
            bucket = low
        else:
            continue

        bucket.append({
            "path": p,
            "name": p.name,
            "priority": priority,
            "reason": reason,
            "sample_rate": sr,
            "bit_rate": br,
        })

    all_cands = high + medium + low
    summary = (
        f"Tìm thấy {len(all_cands)} tệp cần nâng cấp "
        f"(Ưu tiên cao: {len(high)}, Trung bình: {len(medium)}, Nhẹ: {len(low)})."
    )
    return {
        "high": high,
        "medium": medium,
        "low": low,
        "all_candidates": all_cands,
        "summary": summary,
    }


def write_upgrade_playlist(candidates: list[dict[str, Any]], out_m3u8: Path) -> Path:
    """Write an #EXTM3U playlist of upgrade candidate file paths."""
    target = Path(out_m3u8).expanduser().resolve()
    target.parent.mkdir(parents=True, exist_ok=True)
    lines = ["#EXTM3U"]
    for c in candidates:
        p = Path(c["path"])
        lines.append(f"#EXTINF:-1,[{c.get('priority', 'UP')}] {p.stem}")
        lines.append(p.as_posix())
    target.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return target
