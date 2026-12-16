"""EBU R128 loudness & album cohesion auditor."""

from __future__ import annotations

import os
from pathlib import Path
import re
import shutil
import statistics
import subprocess
from typing import Any, Callable

_SUBPROCESS_FLAGS = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
_I_RE = re.compile(r"Integrated loudness:\s*\r?\n\s*I:\s*([+-]?\d+(?:\.\d+)?)\s*LUFS", re.I)
_LRA_RE = re.compile(r"Loudness range:\s*\r?\n\s*LRA:\s*([+-]?\d+(?:\.\d+)?)\s*LU", re.I)
_PEAK_RE = re.compile(r"True peak:\s*\r?\n\s*Peak:\s*([+-]?\d+(?:\.\d+)?)\s*dBFS", re.I)


def measure_track_loudness(path: Path, ffmpeg: str | None = None) -> dict[str, float]:
    """Measure Integrated LUFS, True Peak (dBTP), and LRA (LU) using FFmpeg ebur128."""
    ff = ffmpeg or shutil.which("ffmpeg")
    if not ff:
        raise RuntimeError("Không tìm thấy FFmpeg.")
    src = Path(path).expanduser().resolve()
    if not src.is_file():
        raise FileNotFoundError(src)

    cmd = [
        ff, "-hide_banner", "-nostdin",
        "-i", str(src),
        "-af", "ebur128=peak=true",
        "-f", "null", "-",
    ]
    res = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        creationflags=_SUBPROCESS_FLAGS,
    )
    stderr = res.stderr or ""
    m_i = _I_RE.search(stderr)
    m_lra = _LRA_RE.search(stderr)
    m_pk = _PEAK_RE.search(stderr)
    if not m_i:
        raise RuntimeError(f"Không đọc được chỉ số EBU R128 từ {src.name}.")

    return {
        "integrated_lufs": float(m_i.group(1)),
        "true_peak_dbtp": float(m_pk.group(1)) if m_pk else -99.0,
        "lra_lu": float(m_lra.group(1)) if m_lra else 0.0,
    }


def compute_album_gain_plan(
    tracks: list[Path],
    target_lufs: float = -14.0,
    max_true_peak_dbtp: float = -1.0,
    measure_fn: Callable[[Path], dict[str, float]] | None = None,
) -> dict[str, Any]:
    """Audit loudness across an album/queue and compute uniform safe gain + outlier list."""
    fn = measure_fn or measure_track_loudness
    measured: list[dict[str, Any]] = []
    for p in tracks:
        m = fn(Path(p))
        measured.append({
            "path": str(p),
            "name": Path(p).name,
            "integrated_lufs": float(m["integrated_lufs"]),
            "true_peak_dbtp": float(m["true_peak_dbtp"]),
            "lra_lu": float(m.get("lra_lu", 0.0)),
        })

    if not measured:
        return {
            "tracks": [],
            "album_mean_lufs": 0.0,
            "album_median_lufs": 0.0,
            "album_max_tp_dbtp": -99.0,
            "recommended_gain_db": 0.0,
            "outliers": [],
        }

    lufs_vals = [it["integrated_lufs"] for it in measured]
    tp_vals = [it["true_peak_dbtp"] for it in measured]
    mean_lufs = statistics.fmean(lufs_vals)
    median_lufs = statistics.median(lufs_vals)
    max_tp = max(tp_vals)

    raw_gain = float(target_lufs) - mean_lufs
    headroom_cap = float(max_true_peak_dbtp) - max_tp
    rec_gain = max(-18.0, min(18.0, min(raw_gain, headroom_cap)))

    outliers = [
        it["name"]
        for it in measured
        if abs(it["integrated_lufs"] - median_lufs) > 6.0
    ]

    return {
        "tracks": measured,
        "album_mean_lufs": round(mean_lufs, 2),
        "album_median_lufs": round(median_lufs, 2),
        "album_max_tp_dbtp": round(max_tp, 2),
        "recommended_gain_db": round(rec_gain, 2),
        "outliers": outliers,
    }


def format_loudness_report(plan: dict[str, Any]) -> str:
    """Format a concise Vietnamese EBU R128 audit summary."""
    tracks = plan.get("tracks") or []
    if not tracks:
        return "Không có tệp nào để kiểm toán độ lớn."
    lines = [
        f"Kiểm toán EBU R128 ({len(tracks)} bài):",
        f"- Trung bình Album: {plan['album_mean_lufs']:+.2f} LUFS (Trung vị: {plan['album_median_lufs']:+.2f} LUFS)",
        f"- Đỉnh thực tế cao nhất: {plan['album_max_tp_dbtp']:+.2f} dBTP",
        f"- Gain đồng đều khuyến nghị: {plan['recommended_gain_db']:+.2f} dB",
    ]
    outliers = plan.get("outliers") or []
    if outliers:
        lines.append(f"- Lệch âm lượng (> 6 LU): {', '.join(outliers[:10])}")
    else:
        lines.append("- Độ đồng đều Album: Tốt (không có bài lệch > 6 LU)")
    lines.append("")
    for it in tracks[:25]:
        lines.append(
            f"  * {it['name']}: {it['integrated_lufs']:+.1f} LUFS | Peak {it['true_peak_dbtp']:+.1f} dBTP | LRA {it['lra_lu']:.1f} LU"
        )
    if len(tracks) > 25:
        lines.append(f"  ... và {len(tracks) - 25} bài khác")
    return "\n".join(lines)
