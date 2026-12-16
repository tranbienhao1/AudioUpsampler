from __future__ import annotations

import math
from pathlib import Path
from typing import Any
import wave

import numpy as np


def _write_stereo_wav(dest: Path, audio: np.ndarray, sample_rate: int = 48000) -> Path:
    """Write a stereo float32 array (N, 2) clipped to [-1, 1] as 24-bit PCM WAV."""
    arr = np.asarray(audio, dtype=np.float32)
    if arr.ndim != 2 or arr.shape[1] != 2:
        raise ValueError(f"Expected stereo array (N, 2), got {arr.shape}")
    scaled = np.rint(np.clip(arr, -1.0, 1.0) * 8388607.0).astype("<i4").reshape(-1)
    pcm = scaled.view(np.uint8).reshape(-1, 4)[:, :3].tobytes()
    dest.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(dest), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(3)
        wf.setframerate(int(sample_rate))
        wf.writeframes(pcm)
    return dest


def _one_pole_lowpass(sig: np.ndarray, cutoff_hz: float, sample_rate: int) -> np.ndarray:
    """Apply a fast vectorized first-order low-pass filter per channel via FFT tilt."""
    n = sig.shape[0]
    freqs = np.fft.rfftfreq(n, d=1.0 / float(sample_rate))
    gain = 1.0 / np.sqrt(1.0 + (freqs / float(cutoff_hz)) ** 2)
    spec = np.fft.rfft(sig, axis=0) * gain[:, None]
    return np.fft.irfft(spec, n=n, axis=0).astype(np.float32)


def _normalize_stereo_ir(ir: np.ndarray) -> np.ndarray:
    """Normalize each channel of a stereo IR to unit L2 energy for predictable wet mixing."""
    out = ir.astype(np.float32, copy=True)
    for ch in range(out.shape[1]):
        norm = float(np.linalg.norm(out[:, ch]))
        if norm > 1e-9:
            out[:, ch] /= norm
    peak = float(np.max(np.abs(out)))
    if peak > 0.98:
        out *= 0.98 / peak
    return out


def generate_vocal_plate_ir(
    dest: Path,
    sample_rate: int = 48000,
    rt60: float = 1.05,
    pre_delay_ms: float = 20.0,
) -> Path:
    """Generate a deterministic EMT-140-style stereo vocal plate IR with pre-delay."""
    rng = np.random.default_rng(140)
    pre_samples = max(0, int(round(sample_rate * (pre_delay_ms / 1000.0))))
    tail_samples = max(1024, int(round(sample_rate * rt60)))
    total_samples = pre_samples + tail_samples

    noise = rng.standard_normal((tail_samples, 2), dtype=np.float32)
    t = np.arange(tail_samples, dtype=np.float32) / float(sample_rate)

    # Smooth 15 ms cosine attack after pre-delay to keep vocal transients crisp
    fade_samples = max(1, int(round(sample_rate * 0.015)))
    attack = np.ones(tail_samples, dtype=np.float32)
    n_fade = min(fade_samples, tail_samples)
    attack[:n_fade] = 0.5 * (1.0 - np.cos(math.pi * np.arange(n_fade, dtype=np.float32) / float(n_fade)))

    # Two-band decay: warm body decays over full rt60, airy highs decay over 0.45 * rt60
    decay_body = np.exp(-6.907755 * t / max(rt60, 0.05)).astype(np.float32)
    decay_air = np.exp(-6.907755 * t / max(rt60 * 0.45, 0.03)).astype(np.float32)

    low_band = _one_pole_lowpass(noise, cutoff_hz=1800.0, sample_rate=sample_rate)
    high_band = noise - low_band
    tail = low_band * (decay_body * attack)[:, None] + high_band * (decay_air * attack)[:, None]

    # Subtle cross-channel diffusion for natural plate width without phase collapse
    diff_l = 0.92 * tail[:, 0] + 0.08 * tail[:, 1]
    diff_r = 0.92 * tail[:, 1] + 0.08 * tail[:, 0]
    tail = np.column_stack((diff_l, diff_r))

    ir = np.zeros((total_samples, 2), dtype=np.float32)
    ir[pre_samples:, :] = tail
    ir = _normalize_stereo_ir(ir)
    return _write_stereo_wav(dest, ir, sample_rate=sample_rate)


def generate_room_ambience_ir(
    dest: Path,
    sample_rate: int = 48000,
    rt60: float = 0.42,
    pre_delay_ms: float = 10.0,
) -> Path:
    """Generate a deterministic short studio-room ambience IR with 8 early reflection taps."""
    rng = np.random.default_rng(480)
    pre_samples = max(0, int(round(sample_rate * (pre_delay_ms / 1000.0))))
    tail_samples = max(1024, int(round(sample_rate * rt60)))
    total_samples = pre_samples + tail_samples

    noise = rng.standard_normal((tail_samples, 2), dtype=np.float32)
    t = np.arange(tail_samples, dtype=np.float32) / float(sample_rate)

    fade_samples = max(1, int(round(sample_rate * 0.010)))
    attack = np.ones(tail_samples, dtype=np.float32)
    n_fade = min(fade_samples, tail_samples)
    attack[:n_fade] = 0.5 * (1.0 - np.cos(math.pi * np.arange(n_fade, dtype=np.float32) / float(n_fade)))

    decay_body = np.exp(-6.907755 * t / max(rt60, 0.05)).astype(np.float32)
    decay_air = np.exp(-6.907755 * t / max(rt60 * 0.40, 0.02)).astype(np.float32)
    low_band = _one_pole_lowpass(noise, cutoff_hz=1500.0, sample_rate=sample_rate)
    high_band = _one_pole_lowpass(noise - low_band, cutoff_hz=6500.0, sample_rate=sample_rate)
    tail = low_band * (decay_body * attack)[:, None] + high_band * (decay_air * attack)[:, None]

    ir = np.zeros((total_samples, 2), dtype=np.float32)
    ir[pre_samples:, :] = tail * 0.45

    # 8 stereo-panned early reflections between 10 ms and 36 ms
    taps = [
        (10.0, 0.85, 0.35),
        (13.2, 0.32, 0.82),
        (16.8, 0.72, 0.40),
        (20.5, 0.38, 0.70),
        (24.1, 0.62, 0.34),
        (28.0, 0.30, 0.58),
        (31.7, 0.50, 0.28),
        (35.6, 0.25, 0.46),
    ]
    for ms, g_l, g_r in taps:
        idx = int(round(sample_rate * (ms / 1000.0)))
        if 0 <= idx < total_samples:
            ir[idx, 0] += g_l
            ir[idx, 1] += g_r

    ir = _normalize_stereo_ir(ir)
    return _write_stereo_wav(dest, ir, sample_rate=sample_rate)


def compute_musical_profile(
    stats: dict[str, Any],
    channels: int,
    duration_sec: float,
    has_stem_ai: bool,
    auto_plan: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Compute adaptive warmth, space, stereo width, and stem usage for auto mode."""
    if (auto_plan and auto_plan.get("is_studio_clean")) or channels != 2 or stats.get("is_noisy_speech") or stats.get("is_speech_tag"):
        return {"enabled": False}

    side_mid_db = float(stats.get("side_mid_db", -9.0))
    plr_db = float(stats.get("plr_db", 10.0))
    lra_lu = float(stats.get("lra_lu", 5.0))
    phase_corr = float(stats.get("phase_corr", 1.0))
    lufs = float(stats.get("integrated_lufs", stats.get("lufs", -14.0)))
    tp_db = float(stats.get("true_peak_db", -1.0))
    r_lo = float(stats.get("rms_low_db", -30.0))
    r_md = float(stats.get("rms_mid_db", -25.0))
    r_hi = float(stats.get("rms_high_db", -30.0))

    is_acoustic_dynamic = bool((lufs <= -17.5 and tp_db <= -4.0) or stats.get("is_classical_tag"))

    if side_mid_db < -11.0:
        vocal_wet, inst_wet, full_wet, stereo_slev = 0.13, 0.07, 0.065, 1.22
    elif side_mid_db < -6.5:
        vocal_wet, inst_wet, full_wet, stereo_slev = 0.09, 0.05, 0.045, 1.12
    else:
        vocal_wet, inst_wet, full_wet, stereo_slev = 0.05, 0.03, 0.030, 1.00

    if phase_corr < 0.62:
        stereo_slev = 0.82
    elif phase_corr < 0.75:
        stereo_slev = 1.00

    if is_acoustic_dynamic:
        use_stems = False
        full_wet = 0.02
        warmth_db = 0.0
        use_glue = False
        use_lowmid_clean = False
        use_clarity = False
        use_softclip = False
        mb_split_hz = 80
        if phase_corr >= 0.75 and side_mid_db < -11.0:
            stereo_slev = 1.24
    else:
        warmth_db = 0.7 if (r_md > -65.0 and r_lo < r_md + 1.5) else 0.0
        use_glue = bool(plr_db >= 10.5 and lra_lu >= 5.0 and duration_sec <= 900.0)
        use_lowmid_clean = bool(r_md > -65.0 and r_lo >= r_md - 1.0 and r_lo <= r_md + 5.5)
        use_clarity = plr_db < 13.0
        use_stems = bool(has_stem_ai and duration_sec <= 900.0 and not (auto_plan and auto_plan.get("skip_vocal_stems")))
        use_softclip = True
        mb_split_hz = 180 if phase_corr < 0.62 else 150

        genre = str((auto_plan or {}).get("genre_hint", "") or "")
        if genre in {"electronic", "hiphop"}:
            mb_split_hz = 130
            vocal_wet = min(vocal_wet, 0.06)
        elif genre == "rock":
            use_glue = True
            stereo_slev = max(stereo_slev, 1.08)
        elif genre in {"pop", "vocal"}:
            vocal_wet = max(vocal_wet, 0.10)

    use_deharsh = bool(not is_acoustic_dynamic and r_md > -65.0 and r_hi > r_md - 2.5)
    is_bright_mix = bool(r_md > -65.0 and r_hi > r_md - 4.0)

    return {
        "enabled": True,
        "use_stems": use_stems,
        "vocal_wet": vocal_wet,
        "inst_wet": inst_wet,
        "full_wet": full_wet,
        "stereo_slev": stereo_slev,
        "warmth_db": warmth_db,
        "use_glue": use_glue,
        "use_deharsh": use_deharsh,
        "use_lowmid_clean": use_lowmid_clean,
        "use_clarity": use_clarity,
        "use_softclip": use_softclip,
        "is_acoustic_dynamic": is_acoustic_dynamic,
        "is_bright_mix": is_bright_mix,
        "mb_split_hz": mb_split_hz,
    }
