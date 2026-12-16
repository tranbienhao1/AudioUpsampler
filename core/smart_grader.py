"""Audiophile master quality grader (A+ to F, 0-100) across headroom, dynamics, cleanliness, fidelity."""

from __future__ import annotations

from pathlib import Path
from typing import Any

_LOSSLESS_CODECS = frozenset({"flac", "alac", "pcm_s16le", "pcm_s24le", "pcm_s32le", "pcm_f32le", "wavpack"})


def grade_audio_quality(
    path: Path,
    *,
    metrics: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Score an audio file 0-100 and assign letter grade A+..F with concrete recommendations."""
    src = Path(path)
    m = dict(metrics) if metrics is not None else {}

    if metrics is None:
        try:
            from audio_metrics import inspect_audio

            info = inspect_audio(src)
            m.setdefault("sample_rate", int(info.get("sample_rate") or 0))
            m.setdefault("codec", str(info.get("codec") or ""))
            m.setdefault("bit_rate", int(info.get("bit_rate") or 0))
        except Exception:
            pass
        try:
            import smart_loudness

            loud = smart_loudness.measure_track_loudness(src)
            m.setdefault("true_peak_dbtp", loud["true_peak_dbtp"])
            m.setdefault("lra_lu", loud["lra_lu"])
        except Exception:
            pass
        try:
            import smart_declip

            dc = smart_declip.detect_hard_clipping(src)
            m.setdefault("needs_declip", dc["needs_declip"])
        except Exception:
            pass
        try:
            import smart_stereo

            st = smart_stereo.analyze_stereo_health(src)
            m.setdefault("is_inverted", st["is_inverted"])
            m.setdefault("has_dc_offset", st["has_dc_offset"])
            m.setdefault("has_imbalance", st["has_imbalance"])
        except Exception:
            pass

    recs: list[str] = []

    # 1. Headroom (0..25)
    tp = float(m.get("true_peak_dbtp", -1.0))
    if tp <= -0.8:
        headroom = 25
    elif tp <= -0.2:
        headroom = 18
        recs.append(f"True Peak hơi sát ngưỡng ({tp:+.2f} dBTP), nên giữ <= -0.8 dBTP.")
    elif tp <= 0.0:
        headroom = 8
        recs.append(f"True Peak chạm đỉnh ({tp:+.2f} dBTP), dễ méo inter-sample.")
    else:
        headroom = 0
        recs.append(f"Vượt ngưỡng 0 dBTP ({tp:+.2f} dBTP) — cần hạ gain / limiter.")

    # 2. Dynamics (0..25)
    dr = float(m.get("dr14", 0.0) or 0.0)
    lra = float(m.get("lra_lu", 0.0) or 0.0)
    if dr >= 10.0 or lra >= 7.0:
        dynamics = 25
    elif dr >= 7.0 or lra >= 4.0:
        dynamics = 18
    elif dr >= 4.0 or lra >= 2.0:
        dynamics = 10
        recs.append("Độ động (Dynamic Range) khá nén.")
    else:
        dynamics = 4
        recs.append("Bản master bị nén quá mức (Loudness War / LRA thấp).")

    # 3. Cleanliness (0..25)
    cleanliness = 25
    if m.get("needs_declip"):
        cleanliness -= 12
        recs.append("Phát hiện hard clipping — nên bật Auto-DeClip.")
    if m.get("is_inverted"):
        cleanliness -= 10
        recs.append("Ngược pha kênh L/R — nên bật Auto-Stereo-Fix.")
    if m.get("has_dc_offset") or m.get("has_imbalance"):
        cleanliness -= 6
        recs.append("Có DC offset hoặc lệch cân bằng L/R.")
    cleanliness = max(0, cleanliness)

    # 4. Fidelity (0..25)
    sr = int(m.get("sample_rate") or 44100)
    codec = str(m.get("codec") or "").lower()
    br = int(m.get("bit_rate") or 0)
    is_lossless = (codec in _LOSSLESS_CODECS) or src.suffix.lower() in (".flac", ".wav", ".alac")
    if is_lossless and sr >= 48000:
        fidelity = 25
    elif is_lossless:
        fidelity = 22
    elif br >= 256000:
        fidelity = 16
        recs.append("Nguồn lossy — có thể dùng AI phục chế chi tiết dải cao.")
    else:
        fidelity = 10
        recs.append("Nguồn bitrate thấp — khuyến nghị chạy AI Super-Resolution.")

    score = max(0, min(100, headroom + dynamics + cleanliness + fidelity))
    if score >= 92:
        grade = "A+"
    elif score >= 85:
        grade = "A"
    elif score >= 75:
        grade = "B"
    elif score >= 65:
        grade = "C"
    elif score >= 50:
        grade = "D"
    else:
        grade = "F"

    return {
        "path": str(src),
        "name": src.name,
        "score": score,
        "grade": grade,
        "breakdown": {
            "headroom": headroom,
            "dynamics": dynamics,
            "cleanliness": cleanliness,
            "fidelity": fidelity,
        },
        "recommendations": recs,
    }


def grade_batch_report(paths: list[Path]) -> tuple[list[dict[str, Any]], str]:
    """Grade all files in paths, sort descending by score, and format Vietnamese report."""
    items = [grade_audio_quality(Path(p)) for p in paths]
    items.sort(key=lambda it: -int(it["score"]))
    if not items:
        return [], "Không có tệp nào để chấm điểm."

    avg = sum(int(it["score"]) for it in items) / float(len(items))
    lines = [f"Chấm điểm chất lượng Master ({len(items)} tệp, TB: {avg:.1f}/100):", ""]
    for it in items[:25]:
        rec_s = f" | Gợi ý: {it['recommendations'][0]}" if it["recommendations"] else ""
        lines.append(f"- [{it['grade']}] {it['score']}/100 — {it['name']}{rec_s}")
    if len(items) > 25:
        lines.append(f"... và {len(items) - 25} tệp khác")
    return items, "\n".join(lines)
