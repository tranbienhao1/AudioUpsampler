from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import math
import os
from pathlib import Path
import shutil
import subprocess
from typing import Any

import numpy as np

_SUBPROCESS_FLAGS = getattr(subprocess, "CREATE_NO_WINDOW", 0) if os.name == "nt" else 0
_SR = 48000


def _probe_duration(path: Path) -> float:
    ffprobe = shutil.which("ffprobe")
    if not ffprobe:
        return 0.0
    try:
        res = subprocess.run(
            [ffprobe, "-v", "error", "-show_entries", "format=duration", "-of", "default=nk=1:nw=1", str(path)],
            capture_output=True, text=True, encoding="utf-8", errors="replace",
            creationflags=_SUBPROCESS_FLAGS,
        )
        val = float((res.stdout or "").strip() or "0")
        return val if math.isfinite(val) and val > 0.0 else 0.0
    except Exception:
        return 0.0


def _decode_mid_48k_stereo(path: Path, ffmpeg: str, duration_hint: float = 0.0) -> np.ndarray:
    dur = duration_hint if duration_hint > 0.0 else _probe_duration(path)
    if dur > 90.0:
        chunks = []
        for frac in (0.25, 0.50, 0.75):
            ss = max(0.0, dur * frac - 10.0)
            res = subprocess.run(
                [ffmpeg, "-hide_banner", "-nostdin", "-v", "error", "-ss", f"{ss:.2f}", "-t", "20",
                 "-i", str(path), "-map", "0:a:0", "-vn", "-ar", str(_SR), "-ac", "2", "-f", "f32le", "pipe:1"],
                capture_output=True, creationflags=_SUBPROCESS_FLAGS,
            )
            if res.returncode == 0 and res.stdout:
                chunks.append(np.frombuffer(res.stdout, dtype=np.float32))
        pcm = np.concatenate(chunks) if chunks else np.zeros(0, dtype=np.float32)
    else:
        cmd = [ffmpeg, "-hide_banner", "-nostdin", "-v", "error"]
        if dur > 60.0:
            cmd += ["-ss", f"{max(0.0, dur * 0.5 - 22.5):.2f}", "-t", "45"]
        elif dur > 0.0:
            cmd += ["-t", f"{min(45.0, dur):.2f}"]
        cmd += ["-i", str(path), "-map", "0:a:0", "-vn", "-ar", str(_SR), "-ac", "2", "-f", "f32le", "pipe:1"]
        res = subprocess.run(cmd, capture_output=True, creationflags=_SUBPROCESS_FLAGS)
        if res.returncode or not res.stdout:
            raise RuntimeError(f"Không đọc được âm thanh từ {path.name} để khớp bài mẫu.")
        pcm = np.frombuffer(res.stdout, dtype=np.float32)
    frames = len(pcm) // 2
    if frames < 8192:
        raise ValueError(f"Tệp {path.name} quá ngắn để phân tích tham chiếu.")
    return pcm[: frames * 2].reshape(frames, 2)


def _welch_32_bands(stereo: np.ndarray, centers: np.ndarray) -> tuple[np.ndarray, float, float]:
    """Return (32-band active loudest-50% power dB, stereo side/mid ratio, active RMS dB)."""
    nfft = 8192
    hop = nfft // 2
    win = np.hanning(nfft).astype(np.float32)
    if len(stereo) >= nfft:
        l_frames = np.lib.stride_tricks.sliding_window_view(stereo[:, 0], nfft)[::hop] * win
        r_frames = np.lib.stride_tricks.sliding_window_view(stereo[:, 1], nfft)[::hop] * win
        # Weight toward loudest 50% active frames (Matchering loudest-piece philosophy)
        frame_energy = 0.5 * (np.mean(l_frames ** 2, axis=1) + np.mean(r_frames ** 2, axis=1))
        thresh = float(np.percentile(frame_energy, 50))
        active = frame_energy >= max(thresh, 1e-12)
        if not np.any(active):
            active = np.ones(len(frame_energy), dtype=bool)
        l_act = l_frames[active]
        r_act = r_frames[active]
        psd = 0.5 * (
            np.mean(np.abs(np.fft.rfft(l_act, axis=1)) ** 2, axis=0)
            + np.mean(np.abs(np.fft.rfft(r_act, axis=1)) ** 2, axis=0)
        )
        mid_act = 0.5 * (l_act + r_act)
        side_act = 0.5 * (l_act - r_act)
        mid_rms = float(np.sqrt(np.mean(mid_act * mid_act))) + 1e-12
        side_rms = float(np.sqrt(np.mean(side_act * side_act))) + 1e-12
    else:
        mid = 0.5 * (stereo[:, 0] + stereo[:, 1])
        side = 0.5 * (stereo[:, 0] - stereo[:, 1])
        mid_rms = float(np.sqrt(np.mean(mid * mid))) + 1e-12
        side_rms = float(np.sqrt(np.mean(side * side))) + 1e-12
        psd = np.full(nfft // 2 + 1, 1e-18, dtype=np.float64)

    ms_ratio = side_rms / mid_rms
    rms_db = 20.0 * math.log10(mid_rms)
    psd_db = 10.0 * np.log10(np.maximum(psd, 1e-18))
    freqs = np.fft.rfftfreq(nfft, d=1.0 / float(_SR))

    edges = np.geomspace(28.0, 21000.0, len(centers) + 1)
    band_db = np.empty(len(centers), dtype=np.float64)
    for i in range(len(centers)):
        mask = (freqs >= edges[i]) & (freqs <= edges[i + 1])
        if np.any(mask):
            band_db[i] = float(np.mean(psd_db[mask]))
        else:
            band_db[i] = float(np.interp(centers[i], freqs, psd_db))
    return band_db, ms_ratio, rms_db


def compute_reference_match(
    source: Path,
    reference: Path,
    duration_sec: float = 0.0,
) -> dict[str, Any]:
    """Compute linear-phase 24-band FIR EQ, stereo width ratio, and gain match against a reference track."""
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise RuntimeError("Không tìm thấy FFmpeg trong PATH.")
    ref_path = reference.expanduser().resolve()
    if not ref_path.is_file():
        raise FileNotFoundError(f"Không tìm thấy bài mẫu: {ref_path}")

    with ThreadPoolExecutor(max_workers=2) as ex:
        f_src = ex.submit(_decode_mid_48k_stereo, source, ffmpeg, duration_sec)
        f_ref = ex.submit(_decode_mid_48k_stereo, ref_path, ffmpeg, 0.0)
        src_pcm = f_src.result()
        ref_pcm = f_ref.result()

    centers = np.geomspace(35.0, 18000.0, 32)
    src_bands, src_ms, src_rms = _welch_32_bands(src_pcm, centers)
    ref_bands, ref_ms, ref_rms = _welch_32_bands(ref_pcm, centers)

    norm_mask = (centers >= 100.0) & (centers <= 10000.0)
    src_norm = src_bands - float(np.mean(src_bands[norm_mask]))
    ref_norm = ref_bands - float(np.mean(ref_bands[norm_mask]))
    delta = ref_norm - src_norm

    # Smooth twice with 5-tap Gaussian kernel across log-frequency bands
    kernel = np.array([0.06, 0.24, 0.40, 0.24, 0.06], dtype=np.float64)
    for _ in range(2):
        padded = np.pad(delta, (2, 2), mode="edge")
        delta = np.convolve(padded, kernel, mode="valid")

    # Taper smoothly to 0 dB at sub-bass <= 35 Hz and ultra-high >= 16.5 kHz
    for i, fc in enumerate(centers):
        if fc <= 35.0:
            delta[i] = 0.0
        elif fc < 60.0:
            delta[i] *= (fc - 35.0) / 25.0
        elif fc >= 16500.0:
            delta[i] = 0.0
        elif fc > 13000.0:
            delta[i] *= (16500.0 - fc) / 3500.0

    delta = np.clip(delta, -4.0, 4.0)
    entries = ["entry(0,0)"]
    for fc, g in zip(centers, delta):
        entries.append(f"entry({int(round(fc))},{g:+.2f})")
    entries.append("entry(24000,0)")
    fir_filter = f"firequalizer=gain_entry='{';'.join(entries)}':delay=0.02"

    slev = max(0.85, min(1.25, ref_ms / max(src_ms, 1e-4)))
    gain_db = max(-4.0, min(4.0, ref_rms - src_rms))

    return {
        "fir_filter": fir_filter,
        "slev": round(slev, 3),
        "gain_db": round(gain_db, 2),
        "note": f"MatchRef({ref_path.name}, gain={gain_db:+.1f}dB, width={slev:.2f}x)",
    }
