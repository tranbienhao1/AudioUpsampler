"""Post-upsample audio QA auditor, pair comparison, and multi-mode benchmark."""

from __future__ import annotations

from pathlib import Path
import sys
import tempfile
import time
from typing import Any

_CORE_DIR = str(Path(__file__).resolve().parent)
if _CORE_DIR not in sys.path:
    sys.path.insert(0, _CORE_DIR)

from audio_metrics import (
    analyze_signal,
    compare_spectral_profiles,
    compute_dr14,
    detect_effective_bit_depth,
    inspect_audio,
    verify_flac_integrity,
)


def audit_audio_file(
    path: Path,
    *,
    precomputed_stats: dict[str, Any] | None = None,
    skip_flac_verify: bool = False,
    skip_dnsmos: bool = False,
) -> dict[str, Any]:
    """Audit a single audio file for True Peak, clipping, DR14, bit depth, cutoff, FLAC MD5, and DNSMOS."""
    src = Path(path).expanduser().resolve()
    if not src.is_file():
        raise FileNotFoundError(src)

    info = inspect_audio(src)
    dur = float(info.get("duration", 0.0) or 0.0)
    ch = int(info.get("channels", 2) or 2)
    sr = int(info.get("sample_rate", 0) or 0)
    declared_bits = int(info.get("bits_per_sample", 0) or 0)

    stats = precomputed_stats if precomputed_stats is not None else analyze_signal(src, duration=dur, channels=ch)
    dr14, dr_label = compute_dr14(src, duration=dur)

    eff_bits = declared_bits
    bit_note = ""
    if src.suffix.lower() in {".flac", ".wav", ".aiff", ".aif"} and declared_bits >= 24:
        eff_bits, bit_note = detect_effective_bit_depth(src, declared_bits, duration=dur)

    flac_ok: bool | None = True if (skip_flac_verify and src.suffix.lower() == ".flac") else None
    flac_msg = "FLAC decode OK" if flac_ok else ""
    if src.suffix.lower() == ".flac" and not skip_flac_verify:
        flac_ok, flac_msg = verify_flac_integrity(src)

    dnsmos: dict[str, float] | None = None
    if not skip_dnsmos:
        try:
            import ai_quality

            if ai_quality.is_available():
                dnsmos = ai_quality.score_audio(src, max_windows=2)
        except Exception:
            dnsmos = None

    true_peak_db = float(stats.get("true_peak_db", -99.0))
    lufs = float(stats.get("integrated_lufs", -99.0))
    clipped = int(stats.get("clipped_samples", 0) or 0)
    phase_corr = float(stats.get("phase_corr", 1.0))
    hf_cutoff = bool(stats.get("hf_cutoff", False))
    hf_cliff_db = float(stats.get("hf_cliff_db", 0.0))

    reasons: list[str] = []
    verdict = "PASS"

    if src.stat().st_size < 512:
        verdict = "FAIL"
        reasons.append("empty_file")
    if flac_ok is False:
        verdict = "FAIL"
        reasons.append(f"flac_corrupt:{flac_msg}")
    if clipped > 0:
        verdict = "FAIL"
        reasons.append(f"clipping:{clipped}")

    if verdict != "FAIL":
        if true_peak_db > -0.8:
            verdict = "WARN"
            reasons.append(f"high_true_peak:{true_peak_db:.2f}dBTP")
        if ch == 2 and phase_corr < 0.15:
            verdict = "WARN"
            reasons.append(f"low_phase_corr:{phase_corr:.2f}")
        if declared_bits >= 24 and eff_bits < 20:
            verdict = "WARN"
            reasons.append(f"fake_24bit:{eff_bits}bit")
        if hf_cutoff and hf_cliff_db >= 24.0:
            verdict = "WARN"
            reasons.append(f"sharp_hf_cutoff:{hf_cliff_db:.1f}dB")

    return {
        "path": str(src),
        "size_mb": round(src.stat().st_size / (1024 * 1024), 3),
        "codec": str(info.get("codec", "")),
        "sample_rate": sr,
        "channels": ch,
        "duration": round(dur, 2),
        "declared_bits": declared_bits,
        "effective_bits": eff_bits,
        "bit_note": bit_note,
        "has_cover": bool(info.get("has_cover", False)),
        "integrated_lufs": round(lufs, 2),
        "true_peak_db": round(true_peak_db, 2),
        "clipped_samples": clipped,
        "phase_corr": round(phase_corr, 3),
        "dr14": dr14,
        "dr_label": dr_label,
        "hf_cutoff": hf_cutoff,
        "hf_cliff_db": round(hf_cliff_db, 2),
        "rms_low_db": round(float(stats.get("rms_low_db", -99.0) or -99.0), 2),
        "rms_mid_db": round(float(stats.get("rms_mid_db", -99.0) or -99.0), 2),
        "rms_high_db": round(float(stats.get("rms_high_db", -99.0) or -99.0), 2),
        "noise_hi_db": round(float(stats.get("noise_hi_db", -99.0) or -99.0), 2),
        "flac_ok": flac_ok,
        "flac_msg": flac_msg,
        "dnsmos": dnsmos,
        "verdict": verdict,
        "reasons": reasons,
    }


def audit_upsample_pair(
    before_path: Path,
    after_path: Path,
    *,
    before_stats: dict[str, Any] | None = None,
    skip_after_flac_verify: bool = False,
    skip_after_dnsmos: bool = False,
    skip_before_dnsmos: bool = True,
) -> dict[str, Any]:
    """Compare source and upsampled audio files with objective QA verdict in parallel."""
    from concurrent.futures import ThreadPoolExecutor

    with ThreadPoolExecutor(max_workers=2) as qa_ex:
        f_b = qa_ex.submit(
            audit_audio_file,
            before_path,
            precomputed_stats=before_stats,
            skip_dnsmos=skip_before_dnsmos,
        )
        f_a = qa_ex.submit(
            audit_audio_file,
            after_path,
            skip_flac_verify=skip_after_flac_verify,
            skip_dnsmos=skip_after_dnsmos,
        )
        before = f_b.result()
        after = f_a.result()

    dns_b = (before.get("dnsmos") or {}).get("ovr")
    dns_a = (after.get("dnsmos") or {}).get("ovr")
    spectral = compare_spectral_profiles(before, after)

    return {
        "before": before,
        "after": after,
        "diff": {
            "sample_rate": f"{before['sample_rate']} -> {after['sample_rate']} Hz",
            "true_peak_db": after["true_peak_db"],
            "lufs_delta": round(after["integrated_lufs"] - before["integrated_lufs"], 2),
            "dr14_delta": after["dr14"] - before["dr14"],
            "phase_delta": round(after["phase_corr"] - before["phase_corr"], 3),
            "hf_cutoff_fixed": bool(before["hf_cutoff"] and not after["hf_cutoff"]),
            "hf_cliff_delta_db": round(after["hf_cliff_db"] - before["hf_cliff_db"], 2),
            "dnsmos_ovr_delta": round(float(dns_a) - float(dns_b), 3) if (dns_a is not None and dns_b is not None) else None,
            "spectral": spectral,
        },
        "verdict": after["verdict"],
        "reasons": after["reasons"],
    }


def format_qa_badge(audit: dict[str, Any]) -> str:
    """Return compact single-line QA badge for queue status / notes."""
    v = audit.get("verdict", "PASS")
    tp = audit.get("true_peak_db", -99.0)
    dr = audit.get("dr14", 0)
    cl = audit.get("clipped_samples", 0)
    return f"QA:{v} TP={tp:.1f}dBTP DR{dr} {cl}clip"


def format_qa_report(pair: dict[str, Any]) -> str:
    """Format a human-readable before/after QA audit report."""
    b = pair["before"]
    a = pair["after"]
    d = pair["diff"]
    lines = [
        f"Verdict: {pair['verdict']}" + (f" ({', '.join(pair['reasons'])})" if pair["reasons"] else ""),
        f"Before: {Path(b['path']).name} | {b['codec']} {b['sample_rate']}Hz | LUFS={b['integrated_lufs']} | TP={b['true_peak_db']}dBTP | DR{b['dr14']} | Phase={b['phase_corr']} | Cutoff={b['hf_cutoff']}({b['hf_cliff_db']}dB)",
        f"After : {Path(a['path']).name} | {a['codec']} {a['sample_rate']}Hz | LUFS={a['integrated_lufs']} | TP={a['true_peak_db']}dBTP | DR{a['dr14']} | Phase={a['phase_corr']} | Cutoff={a['hf_cutoff']}({a['hf_cliff_db']}dB) | Cover={a['has_cover']}",
        f"Diff  : {d['sample_rate']} | LUFS {d['lufs_delta']:+.2f} | DR {d['dr14_delta']:+d} | Phase {d['phase_delta']:+.3f} | HF_cutoff_fixed={d['hf_cutoff_fixed']}",
    ]
    spectral = d.get("spectral") or {}
    if spectral:
        lines.append(
            f"Spectrum: max Δ={float(spectral.get('max_abs_db', 0.0)):.2f}dB | "
            f"level={spectral.get('severity', 'unknown')} | "
            f"overprocessed={bool(spectral.get('overprocessed', False))}"
        )
    if a.get("dnsmos"):
        dm = a["dnsmos"]
        lines.append(f"DNSMOS: OVR={dm['ovr']:.2f} SIG={dm['sig']:.2f} BAK={dm['bak']:.2f}")
    return "\n".join(lines)


def run_upsample_benchmark(
    input_path: Path,
    modes: list[str] | None = None,
    output_format: str = "flac16",
    sample_rate: int = 48000,
    normalize: bool = True,
) -> dict[str, Any]:
    """Run upsample_to_flac across multiple modes into temp dir and audit each output."""
    import pipeline

    src = Path(input_path).expanduser().resolve()
    if not src.is_file():
        raise FileNotFoundError(src)
    mode_list = modes or ["off", "auto"]
    results: list[dict[str, Any]] = []

    with tempfile.TemporaryDirectory(prefix="qa_bench_") as td:
        out_dir = Path(td)
        for mode in mode_list:
            notes: list[str] = []
            t0 = time.monotonic()
            dest = pipeline.upsample_to_flac(
                src,
                output_dir=out_dir / mode,
                sample_rate=sample_rate,
                overwrite=True,
                clean=mode,
                normalize=normalize,
                info_out=notes,
                output_format=output_format,
                package_rar=False,
            )
            dt = round(time.monotonic() - t0, 2)
            if dest is None:
                results.append({"mode": mode, "elapsed_sec": dt, "verdict": "SKIP"})
                continue
            pair = audit_upsample_pair(src, dest)
            results.append({
                "mode": mode,
                "elapsed_sec": dt,
                "notes": notes,
                "verdict": pair["verdict"],
                "reasons": pair["reasons"],
                "after": pair["after"],
                "diff": pair["diff"],
            })

    return {"input": str(src), "output_format": output_format, "sample_rate": sample_rate, "results": results}
