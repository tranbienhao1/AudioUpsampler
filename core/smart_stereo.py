"""Stereo health diagnostic (DC offset, inverted polarity, L/R imbalance, dual-mono) & auto-repair."""

from __future__ import annotations

import math
import os
from pathlib import Path
import shutil
import struct
import subprocess
from typing import Any

_SUBPROCESS_FLAGS = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0


def analyze_stereo_health(
    path: Path,
    ffmpeg: str | None = None,
    max_sec: float = 45.0,
) -> dict[str, Any]:
    """Inspect stereo balance, phase correlation, DC offset, and dual-mono state."""
    ff = ffmpeg or shutil.which("ffmpeg")
    if not ff:
        raise RuntimeError("Không tìm thấy FFmpeg.")
    src = Path(path).expanduser().resolve()
    if not src.is_file():
        raise FileNotFoundError(src)

    cmd = [
        ff, "-hide_banner", "-nostdin", "-v", "error",
        "-i", str(src),
        "-ac", "2", "-ar", "16000",
        "-t", f"{max(1.0, float(max_sec)):.2f}",
        "-f", "f32le", "pipe:1",
    ]
    res = subprocess.run(cmd, capture_output=True, creationflags=_SUBPROCESS_FLAGS)
    raw = res.stdout or b""
    n_pairs = len(raw) // 8
    if n_pairs <= 0:
        return {
            "path": str(src),
            "name": src.name,
            "dc_offset_l": 0.0,
            "dc_offset_r": 0.0,
            "rms_l": 0.0,
            "rms_r": 0.0,
            "lr_imbalance_db": 0.0,
            "phase_correlation": 1.0,
            "side_ratio_db": -99.0,
            "has_dc_offset": False,
            "is_inverted": False,
            "has_imbalance": False,
            "is_dual_mono": False,
            "issues": [],
        }

    try:
        import numpy as np

        arr = np.frombuffer(raw[: n_pairs * 8], dtype="<f4").reshape(n_pairs, 2)
        left = arr[:, 0].astype(np.float64, copy=False)
        right = arr[:, 1].astype(np.float64, copy=False)
        dc_l = float(np.mean(left))
        dc_r = float(np.mean(right))
        lc = left - dc_l
        rc = right - dc_r
        sum_l2 = float(np.dot(lc, lc))
        sum_r2 = float(np.dot(rc, rc))
        sum_lr = float(np.dot(lc, rc))
        m_s = lc + rc
        s_s = lc - rc
        sum_mid2 = float(np.dot(m_s, m_s))
        sum_side2 = float(np.dot(s_s, s_s))
    except ImportError:
        vals = struct.unpack(f"<{n_pairs * 2}f", raw[: n_pairs * 8])
        left_p = vals[0::2]
        right_p = vals[1::2]

        dc_l = sum(left_p) / float(n_pairs)
        dc_r = sum(right_p) / float(n_pairs)

        sum_l2 = 0.0
        sum_r2 = 0.0
        sum_lr = 0.0
        sum_mid2 = 0.0
        sum_side2 = 0.0
        for l_s, r_s in zip(left_p, right_p):
            lc_p = l_s - dc_l
            rc_p = r_s - dc_r
            sum_l2 += lc_p * lc_p
            sum_r2 += rc_p * rc_p
            sum_lr += lc_p * rc_p
            m_s_p = lc_p + rc_p
            s_s_p = lc_p - rc_p
            sum_mid2 += m_s_p * m_s_p
            sum_side2 += s_s_p * s_s_p

    rms_l = math.sqrt(sum_l2 / float(n_pairs))
    rms_r = math.sqrt(sum_r2 / float(n_pairs))
    rms_mid = math.sqrt(sum_mid2 / float(n_pairs))
    rms_side = math.sqrt(sum_side2 / float(n_pairs))

    lr_imb_db = 20.0 * math.log10((rms_l + 1e-9) / (rms_r + 1e-9))
    denom = math.sqrt(sum_l2 * sum_r2) + 1e-12
    phase_corr = sum_lr / denom
    side_ratio_db = 20.0 * math.log10((rms_side + 1e-9) / (rms_mid + 1e-9))

    has_dc = abs(dc_l) > 0.02 or abs(dc_r) > 0.02
    is_inv = phase_corr < -0.5 and (rms_l > 1e-4 or rms_r > 1e-4)
    has_imb = abs(lr_imb_db) > 2.5 and rms_l > 1e-4 and rms_r > 1e-4
    is_dual = side_ratio_db < -45.0 and phase_corr > 0.99 and rms_l > 1e-4

    issues: list[str] = []
    if has_dc:
        issues.append("DC_Offset")
    if is_inv:
        issues.append("Inverted_Phase")
    if has_imb:
        issues.append(f"LR_Imbalance({lr_imb_db:+.1f}dB)")
    if is_dual:
        issues.append("Dual_Mono")

    return {
        "path": str(src),
        "name": src.name,
        "dc_offset_l": round(dc_l, 5),
        "dc_offset_r": round(dc_r, 5),
        "rms_l": round(rms_l, 5),
        "rms_r": round(rms_r, 5),
        "lr_imbalance_db": round(lr_imb_db, 2),
        "phase_correlation": round(phase_corr, 4),
        "side_ratio_db": round(side_ratio_db, 2),
        "has_dc_offset": has_dc,
        "is_inverted": is_inv,
        "has_imbalance": has_imb,
        "is_dual_mono": is_dual,
        "issues": issues,
    }


def build_stereo_fix_filters(health: dict[str, Any]) -> list[str]:
    """Build non-clipping FFmpeg audio filters to repair detected stereo issues."""
    filters: list[str] = []
    if health.get("has_dc_offset"):
        filters.append("highpass=f=10:poles=1")
    if health.get("is_inverted"):
        filters.append("aeval='val(0)|-val(1)'")
    if health.get("has_imbalance"):
        imb_db = float(health.get("lr_imbalance_db", 0.0) or 0.0)
        corr_db = min(6.0, abs(imb_db))
        att = math.pow(10.0, -corr_db / 20.0)
        if imb_db > 0.0:
            # Left is louder -> attenuate left safely
            filters.append(f"pan=stereo|c0={att:.4f}*c0|c1=1.0000*c1")
        else:
            # Right is louder -> attenuate right safely
            filters.append(f"pan=stereo|c0=1.0000*c0|c1={att:.4f}*c1")
    return filters


def format_stereo_report(items: list[dict[str, Any]]) -> str:
    """Format a concise Vietnamese summary report for stereo health audits."""
    if not items:
        return "Không có tệp nào để kiểm tra Stereo."
    bad = [it for it in items if it.get("issues")]
    lines = [
        f"Kiểm tra sức khỏe Stereo ({len(items)} tệp, {len(bad)} tệp có vấn đề):",
        "",
    ]
    for it in items[:25]:
        iss = ", ".join(it.get("issues") or []) or "OK"
        lines.append(
            f"- {it['name']}: {iss} (Phase={it['phase_correlation']:+.2f}, L/R={it['lr_imbalance_db']:+.1f} dB)"
        )
    if len(items) > 25:
        lines.append(f"... và {len(items) - 25} tệp khác")
    return "\n".join(lines)
