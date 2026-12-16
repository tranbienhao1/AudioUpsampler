"""Source authenticity triage: Fake-Lossless, Fake-24bit, True Hi-Res, and Lossy bitrate detector."""

from __future__ import annotations

from collections import Counter
from pathlib import Path
import sys
from typing import Any

_CORE_DIR = str(Path(__file__).resolve().parent)
if _CORE_DIR not in sys.path:
    sys.path.insert(0, _CORE_DIR)

_LOSSLESS_CODECS = frozenset({"flac", "pcm_s16le", "pcm_s24le", "pcm_s32le", "pcm_f32le", "alac", "wavpack", "ape"})


def classify_authenticity(
    info: dict[str, Any],
    stats: dict[str, Any],
    effective_bits: int | None = None,
) -> dict[str, Any]:
    """Classify an audio file as FAKE_LOSSLESS, FAKE_24BIT, TRUE_HIRES, TRUE_LOSSLESS, or LOSSY_*."""
    codec = str(info.get("codec", "") or "").lower()
    sample_rate = int(info.get("sample_rate", 0) or 0)
    bitrate = int(info.get("bit_rate", 0) or 0)
    declared_bits = int(info.get("bits_per_sample", 0) or 0)
    eff_bits = int(effective_bits if effective_bits is not None else declared_bits)

    is_lossless = codec in _LOSSLESS_CODECS or codec.startswith("pcm_")
    hf_cutoff = bool(stats.get("hf_cutoff"))
    hf_cliff = float(stats.get("hf_cliff_db", 0.0) or 0.0)
    cutoff_hz = int(stats.get("hf_cutoff_hz", 0) or 0)

    if is_lossless and hf_cutoff and hf_cliff >= 18.0 and 0 < cutoff_hz <= 20000:
        verdict = "FAKE_LOSSLESS"
        label_vi = f"FAKE LOSSLESS (cắt {cutoff_hz}Hz / {hf_cliff:.1f}dB)"
        needs_ai_bwe = True
    elif is_lossless and declared_bits >= 24 and 0 < eff_bits <= 16:
        verdict = "FAKE_24BIT"
        label_vi = f"FAKE 24-BIT (thực chất {eff_bits}-bit đệm 0)"
        needs_ai_bwe = False
    elif is_lossless and (sample_rate >= 88200 or eff_bits >= 20):
        verdict = "TRUE_HIRES"
        label_vi = f"HI-RES THẬT ({sample_rate}Hz / {eff_bits or declared_bits}-bit)"
        needs_ai_bwe = False
    elif is_lossless:
        verdict = "TRUE_LOSSLESS"
        label_vi = f"LOSSLESS THẬT ({sample_rate}Hz)"
        needs_ai_bwe = False
    elif hf_cutoff and (0 < cutoff_hz <= 16500 or (0 < bitrate <= 160000)):
        verdict = "LOSSY_HEAVY"
        label_vi = f"LOSSY NÉN MẠNH ({codec.upper()}, cắt {cutoff_hz or '?'}Hz)"
        needs_ai_bwe = True
    else:
        verdict = "LOSSY_OK"
        label_vi = f"LOSSY ({codec.upper()} {sample_rate}Hz)"
        needs_ai_bwe = hf_cutoff

    return {
        "verdict": verdict,
        "label_vi": label_vi,
        "needs_ai_bwe": needs_ai_bwe,
        "effective_bits": eff_bits,
        "cutoff_hz": cutoff_hz,
        "hf_cliff_db": round(hf_cliff, 1),
    }


def assess_source_authenticity(source: Path) -> dict[str, Any]:
    """Probe an audio file and classify its true spectral/bit-depth authenticity."""
    import audio_metrics

    src = Path(source).expanduser().resolve()
    info = audio_metrics.inspect_audio(src)
    dur = float(info.get("duration", 0.0) or 0.0)
    ch = int(info.get("channels", 2) or 2)
    declared_bits = int(info.get("bits_per_sample", 0) or 0)
    stats = audio_metrics.analyze_signal(src, duration=dur, channels=ch)
    eff_bits = declared_bits
    if declared_bits >= 24:
        eff_bits, _ = audio_metrics.detect_effective_bit_depth(src, declared_bits, duration=dur)
    res = classify_authenticity(info, stats, effective_bits=eff_bits)
    res["path"] = str(src)
    res["name"] = src.name
    return res


def triage_queue(paths: list[Path]) -> dict[str, Any]:
    """Audit a list of audio paths and summarize Fake-Lossless / Fake-24bit / Hi-Res counts."""
    items: list[dict[str, Any]] = []
    counts: Counter[str] = Counter()
    for p in paths:
        try:
            item = assess_source_authenticity(p)
        except Exception as exc:
            item = {
                "path": str(p),
                "name": p.name,
                "verdict": "ERROR",
                "label_vi": f"Lỗi kiểm tra: {exc}",
                "needs_ai_bwe": False,
                "effective_bits": 0,
                "cutoff_hz": 0,
                "hf_cliff_db": 0.0,
            }
        items.append(item)
        counts[item["verdict"]] += 1

    summary = (
        f"Quét {len(items)} tệp: "
        f"{counts['FAKE_LOSSLESS']} Fake Lossless, "
        f"{counts['FAKE_24BIT']} Fake 24-bit, "
        f"{counts['LOSSY_HEAVY']} Lossy nén mạnh, "
        f"{counts['TRUE_HIRES'] + counts['TRUE_LOSSLESS']} Lossless/Hi-Res thật."
    )
    return {"items": items, "counts": dict(counts), "summary": summary}
