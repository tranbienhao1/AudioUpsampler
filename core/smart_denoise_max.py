"""Ultra-smooth maximum noise reduction, adaptive noise profiling, and high-precision resampling."""

from __future__ import annotations

import os
from pathlib import Path
import shutil
import subprocess
from typing import Any

try:
    import numpy as np
except ImportError:  # pragma: no cover - optional runtime
    np = None  # type: ignore[assignment]

_SUBPROCESS_FLAGS = getattr(subprocess, "CREATE_NO_WINDOW", 0) if os.name == "nt" else 0

_TIER_ORDER = ("CLEAN", "LIGHT", "MODERATE", "HEAVY", "EXTREME")
_DF3_ATTEN_BY_TIER: dict[str, float] = {
    "CLEAN": 12.0,
    "LIGHT": 18.0,
    "MODERATE": 24.0,
    "HEAVY": 30.0,
    "EXTREME": 36.0,
}


def _default_profile() -> dict[str, Any]:
    return {
        "noise_floor_db": -60.0,
        "peak_rms_db": -14.0,
        "snr_db": 46.0,
        "rumble_db": -70.0,
        "hiss_db": -65.0,
        "tier": "CLEAN",
        "recommended_df3_atten_db": 12.0,
    }


def _classify_tier(noise_floor_db: float) -> str:
    if noise_floor_db < -58.0:
        return "CLEAN"
    if noise_floor_db < -48.0:
        return "LIGHT"
    if noise_floor_db < -38.0:
        return "MODERATE"
    if noise_floor_db < -28.0:
        return "HEAVY"
    return "EXTREME"


def analyze_noise_profile(
    path: Path,
    ffmpeg: str | None = None,
    max_sec: float = 30.0,
) -> dict[str, Any]:
    """Decode up to max_sec mono 48kHz audio and measure noise floor, rumble, hiss, and tier."""
    ff = ffmpeg or shutil.which("ffmpeg")
    if not ff or np is None or not Path(path).is_file():
        return _default_profile()

    cmd = [
        ff,
        "-hide_banner",
        "-nostdin",
        "-v",
        "error",
        "-t",
        f"{max(1.0, float(max_sec)):.2f}",
        "-i",
        str(path),
        "-ar",
        "48000",
        "-ac",
        "1",
        "-f",
        "f32le",
        "pipe:1",
    ]
    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            creationflags=_SUBPROCESS_FLAGS,
            timeout=30,
        )
    except Exception:
        return _default_profile()

    if proc.returncode != 0 or not proc.stdout:
        return _default_profile()

    samples = np.frombuffer(proc.stdout, dtype=np.float32)
    frame_len = 2400  # 50 ms at 48 kHz
    n_frames = samples.size // frame_len
    if n_frames < 2:
        return _default_profile()

    frames = samples[: n_frames * frame_len].reshape(n_frames, frame_len)
    rms = np.sqrt(np.mean(frames.astype(np.float64) ** 2, axis=1) + 1e-18)
    rms_db = np.clip(20.0 * np.log10(rms), -96.0, 0.0)

    noise_floor_db = float(np.clip(np.percentile(rms_db, 10.0), -96.0, -6.0))
    peak_rms_db = float(np.clip(np.percentile(rms_db, 95.0), -96.0, 0.0))
    snr_db = float(max(0.0, peak_rms_db - noise_floor_db))

    # Spectral distribution on the quietest 25% of frames
    n_quiet = max(1, n_frames // 4)
    quiet_idx = np.argsort(rms_db)[:n_quiet]
    quiet_frames = frames[quiet_idx].astype(np.float64)
    win = np.hanning(frame_len)[None, :]
    spec = np.abs(np.fft.rfft(quiet_frames * win, axis=1)) ** 2
    mean_pow = np.mean(spec, axis=0) / (np.sum(win**2) + 1e-18)
    freqs = np.fft.rfftfreq(frame_len, d=1.0 / 48000.0)

    rumble_mask = (freqs >= 20.0) & (freqs <= 120.0)
    hiss_mask = (freqs >= 4000.0) & (freqs <= 16000.0)
    rumble_pow = float(np.sum(mean_pow[rumble_mask])) if np.any(rumble_mask) else 1e-18
    hiss_pow = float(np.sum(mean_pow[hiss_mask])) if np.any(hiss_mask) else 1e-18

    rumble_db = float(np.clip(10.0 * np.log10(max(rumble_pow, 1e-18)), -96.0, 0.0))
    hiss_db = float(np.clip(10.0 * np.log10(max(hiss_pow, 1e-18)), -96.0, 0.0))

    tier = _classify_tier(noise_floor_db)
    return {
        "noise_floor_db": round(noise_floor_db, 2),
        "peak_rms_db": round(peak_rms_db, 2),
        "snr_db": round(snr_db, 2),
        "rumble_db": round(rumble_db, 2),
        "hiss_db": round(hiss_db, 2),
        "tier": tier,
        "recommended_df3_atten_db": _DF3_ATTEN_BY_TIER[tier],
    }


def build_ultra_smooth_denoise_filters(
    profile: dict[str, Any],
    *,
    strength: str = "max",
    preserve_air: bool = True,
    skip_primary_ai: bool = False,
) -> list[str]:
    """Build cascaded multi-stage smooth denoise FFmpeg filters without gate pumping."""
    tier = str(profile.get("tier", "MODERATE")).upper()
    if tier not in _TIER_ORDER:
        tier = "MODERATE"
    hiss_db = float(profile.get("hiss_db", -60.0))

    if tier == "CLEAN" and strength != "max":
        return [
            "highpass=f=24:poles=2",
            "afftdn=nr=4:nf=-52:tn=1",
        ]

    hp_freq = 35 if tier in {"HEAVY", "EXTREME"} else 28
    filters: list[str] = [
        f"highpass=f={hp_freq}:poles=2",
        "adeclick=t=2",
    ]

    if skip_primary_ai:
        filters.extend([
            "afftdn=nr=6:nf=-46:tn=1",
            "compand=attacks=0.025:decays=0.40:soft-knee=6:points=-80/-96|-54/-60|-40/-40|0/0",
        ])
        if hiss_db > -50.0:
            filters.append("deesser=i=0.20:m=0.4:f=0.5:s=o")
        return filters

    if tier == "CLEAN":
        filters.extend([
            "afftdn=nr=5:nf=-50:tn=1",
            "compand=attacks=0.025:decays=0.42:soft-knee=6:points=-80/-92|-58/-60|-44/-44|0/0",
        ])
    elif tier == "LIGHT":
        filters.extend([
            "afftdn=nr=7:nf=-46:tn=1",
            "compand=attacks=0.025:decays=0.40:soft-knee=6:points=-80/-92|-56/-60|-42/-42|0/0",
        ])
    elif tier == "MODERATE":
        filters.extend([
            "afftdn=nr=10:nf=-38:tn=1",
            "afftdn=nr=7:nf=-44:tn=1",
            "compand=attacks=0.02:decays=0.38:soft-knee=6:points=-80/-96|-52/-60|-38/-38|0/0",
            "anlmdn=s=0.00008:p=0.002:r=0.006",
        ])
    elif tier == "HEAVY":
        filters.extend([
            "afftdn=nr=16:nf=-20:tn=1",
            "afftdn=nr=12:nf=-28:tn=1",
            "compand=attacks=0.02:decays=0.36:soft-knee=6:points=-80/-100|-42/-58|-28/-28|0/0",
            "anlmdn=s=0.00012:p=0.002:r=0.006",
            "deesser=i=0.28:m=0.45:f=0.5:s=o",
        ])
    else:  # EXTREME
        filters.extend([
            "afftdn=nr=18:nf=-20:tn=1",
            "afftdn=nr=14:nf=-26:tn=1",
            "afftdn=nr=10:nf=-34:tn=1",
            "compand=attacks=0.02:decays=0.35:soft-knee=6:points=-80/-100|-38/-54|-24/-24|0/0",
            "anlmdn=s=0.00015:p=0.002:r=0.006",
            "deesser=i=0.35:m=0.45:f=0.5:s=o",
        ])

    if not preserve_air and tier in {"HEAVY", "EXTREME"}:
        filters.append("lowpass=f=17500:poles=2")

    return filters


def build_ultra_smooth_resample_filter(
    target_rate: int,
    output_format: str,
    use_soxr: bool,
    *,
    ultra_smooth: bool = True,
) -> str:
    """Build highest-precision SoXR or 128-tap SWR aresample filter with Shibata/triangular_hp dither."""
    if use_soxr:
        res_opt = "resampler=soxr:precision=33" if ultra_smooth else "resampler=soxr:precision=28"
    else:
        res_opt = (
            "resampler=swr:filter_size=128:phase_shift=12:cutoff=0.985:kaiser_beta=14"
            if ultra_smooth
            else "resampler=swr:filter_size=64:phase_shift=10:cutoff=0.98"
        )
    flt = f"aresample={int(target_rate)}:{res_opt}"
    if output_format == "flac16":
        dither = "shibata" if int(target_rate) in (44100, 48000) else "triangular_hp"
        flt += f":osf=s16:dither_method={dither}"
    return flt


def smooth_crossfade_arrays(prev_tail: Any, next_head: Any) -> Any:
    """Apply C1 raised-cosine (Hann) crossfade with exact unity sum across 1D or (C, N) arrays."""
    if np is None:
        n = len(prev_tail)
        if n == 0:
            return prev_tail
        if n == 1:
            return [0.5 * (prev_tail[0] + next_head[0])]
        import math

        out = []
        denom = float(n - 1)
        for i in range(n):
            w_in = 0.5 * (1.0 - math.cos(math.pi * i / denom))
            w_out = 1.0 - w_in
            out.append(prev_tail[i] * w_out + next_head[i] * w_in)
        return out

    tail_arr = np.asarray(prev_tail)
    head_arr = np.asarray(next_head)
    if tail_arr.shape != head_arr.shape:
        raise ValueError(f"Shape mismatch: {tail_arr.shape} != {head_arr.shape}")
    n = tail_arr.shape[-1]
    if n == 0:
        return tail_arr.copy()
    if n == 1:
        return (0.5 * (tail_arr + head_arr)).astype(tail_arr.dtype, copy=False)

    t = np.linspace(0.0, np.pi, n, dtype=np.float64)
    w_in = 0.5 * (1.0 - np.cos(t))
    w_out = 1.0 - w_in
    if tail_arr.ndim > 1:
        shape = (1,) * (tail_arr.ndim - 1) + (n,)
        w_in = w_in.reshape(shape)
        w_out = w_out.reshape(shape)
    blended = tail_arr.astype(np.float64) * w_out + head_arr.astype(np.float64) * w_in
    return blended.astype(tail_arr.dtype, copy=False)
