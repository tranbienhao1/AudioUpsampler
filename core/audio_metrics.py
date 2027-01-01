"""Audio stream inspection, signal analysis, DR14, and FLAC integrity verification."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
from typing import Any

import numpy as np

_CORE_DIR = str(Path(__file__).resolve().parent)
if _CORE_DIR not in sys.path:
    sys.path.insert(0, _CORE_DIR)

_SUBPROCESS_FLAGS = getattr(subprocess, "CREATE_NO_WINDOW", 0) if os.name == "nt" else 0

def inspect_audio(source: Path) -> dict[str, Any]:
    """Read basic audio stream metadata, duration, and cover-art presence via FFprobe."""
    ffprobe = shutil.which("ffprobe")
    if not ffprobe:
        raise RuntimeError("Không tìm thấy ffprobe. Hãy cài FFmpeg đầy đủ và thêm vào PATH.")
    res = subprocess.run(
        [ffprobe, "-v", "error", "-show_streams", "-show_format", "-of", "json", str(source)],
        capture_output=True, text=True, encoding="utf-8", errors="replace",
        creationflags=_SUBPROCESS_FLAGS,
    )
    if res.returncode:
        raise RuntimeError(res.stderr.strip() or "FFprobe không đọc được tệp")
    payload = json.loads(res.stdout or "{}")
    streams = payload.get("streams", [])
    fmt = payload.get("format", {})
    audio = next((s for s in streams if s.get("codec_type") == "audio"), None)
    if not audio:
        raise ValueError("Không tìm thấy audio stream trong tệp")
    has_cover = any(
        s.get("codec_type") == "video"
        and int((s.get("disposition") or {}).get("attached_pic", 0) or 0) == 1
        for s in streams
    )
    bit_rate = audio.get("bit_rate") or fmt.get("bit_rate") or 0
    duration = audio.get("duration") or fmt.get("duration") or 0.0
    return {
        "codec": str(audio.get("codec_name", "unknown")),
        "sample_rate": int(audio.get("sample_rate", 0) or 0),
        "channels": int(audio.get("channels", 0) or 0),
        "bits_per_sample": int(audio.get("bits_per_raw_sample") or audio.get("bits_per_sample") or 0),
        "bit_rate": int(float(bit_rate) if bit_rate else 0),
        "duration": float(duration) if duration else 0.0,
        "has_cover": has_cover,
    }


def _extract_stat(text: str, pattern: str, default: float) -> float:
    matches = re.findall(pattern, text, re.I)
    if not matches:
        return default
    try:
        val = float(matches[-1])
        return val if math.isfinite(val) else default
    except ValueError:
        return default


def _split_astats_blocks(log: str) -> list[str]:
    """Group FFmpeg stderr lines by Parsed_astats_<id> instance in appearance order."""
    blocks: dict[str, list[str]] = {}
    order: list[str] = []
    for line in log.splitlines():
        m = re.match(r"^\[(Parsed_astats_\d+)\s+@", line)
        if m:
            tag = m.group(1)
            if tag not in blocks:
                blocks[tag] = []
                order.append(tag)
            blocks[tag].append(line)
    sorted_tags = sorted(blocks.keys(), key=lambda t: int(t.rsplit("_", 1)[1]))
    return ["\n".join(blocks[tag]) for tag in sorted_tags]


def _extract_lr_rms(main_block: str) -> tuple[float | None, float | None]:
    """Extract Channel 1 and Channel 2 RMS level dB from the main astats block."""
    ch1: float | None = None
    ch2: float | None = None
    current_ch: str | None = None
    for line in main_block.splitlines():
        m_ch = re.search(r"Channel:\s*(\d+)", line)
        if m_ch:
            current_ch = m_ch.group(1)
            continue
        if "Overall" in line:
            current_ch = None
            continue
        m_rms = re.search(r"RMS level dB:\s*([-+]?\d+(?:\.\d+)?|-?inf|nan)", line, re.I)
        if m_rms and current_ch in {"1", "2"}:
            try:
                val = float(m_rms.group(1))
                if math.isfinite(val):
                    if current_ch == "1":
                        ch1 = val
                    else:
                        ch2 = val
            except ValueError:
                pass
    return ch1, ch2


def _estimate_noise_profile(
    source: Path, duration: float = 0.0, channels: int = 2
) -> tuple[float, float, float, float, float, float, float, int]:
    """Estimate high-band noise floor, flatness, stereo side/mid, speech dynamics, 14k/17.5k/20.5k bands, and exact HF xover."""
    try:
        import numpy as np
    except Exception:
        return -46.0, 0.3, 0.0, 0.0, -60.0, -65.0, -68.0, 0
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        return -46.0, 0.3, 0.0, 0.0, -60.0, -65.0, -68.0, 0

    ch = max(1, min(2, int(channels or 2)))
    sr = 48000
    if duration > 120.0:
        pcm_chunks = []
        for frac in (0.20, 0.50, 0.80):
            ss_w = max(0.0, duration * frac - 7.5)
            cmd_w = [
                ffmpeg, "-hide_banner", "-loglevel", "error", "-nostdin",
                "-ss", f"{ss_w:.1f}", "-t", "15",
                "-i", str(source), "-f", "f32le", "-ac", str(ch), "-ar", str(sr), "pipe:1",
            ]
            res_w = subprocess.run(cmd_w, capture_output=True, creationflags=_SUBPROCESS_FLAGS)
            if res_w.returncode == 0 and res_w.stdout:
                n_w = len(res_w.stdout) // (4 * ch)
                if n_w > 0:
                    pcm_chunks.append(np.frombuffer(res_w.stdout[: n_w * 4 * ch], dtype=np.float32).reshape(-1, ch))
        if not pcm_chunks:
            return -46.0, 0.3, 0.0, 0.0, -60.0, -65.0, -68.0, 0
        pcm = np.concatenate(pcm_chunks, axis=0)
    else:
        cmd = [ffmpeg, "-hide_banner", "-loglevel", "error", "-nostdin"]
        if duration > 45.0:
            cmd += ["-ss", f"{max(0.0, duration / 2.0 - 15.0):.1f}", "-t", "30"]
        cmd += ["-i", str(source), "-f", "f32le", "-ac", str(ch), "-ar", str(sr), "pipe:1"]
        res = subprocess.run(cmd, capture_output=True, creationflags=_SUBPROCESS_FLAGS)
        if res.returncode or not res.stdout:
            return -46.0, 0.3, 0.0, 0.0, -60.0, -65.0, -68.0, 0
        pcm = np.frombuffer(res.stdout, dtype=np.float32).reshape(-1, ch)
    if ch == 2:
        mid = 0.5 * (pcm[:, 0] + pcm[:, 1])
        side = 0.5 * (pcm[:, 0] - pcm[:, 1])
        mid_rms = float(np.sqrt(np.mean(mid * mid))) + 1e-12
        side_rms = float(np.sqrt(np.mean(side * side))) + 1e-12
        side_mid_db = round(20.0 * math.log10(side_rms / mid_rms), 1)
        x = mid
    else:
        side_mid_db = -99.0
        x = pcm[:, 0]

    pad = int(0.15 * sr)
    if len(x) > 3 * pad:
        x = x[pad:-pad]
    hop = 2048
    n = len(x) // hop
    if n < 8:
        return -80.0, 0.0, side_mid_db, 0.0, -60.0, -65.0, -68.0, 0

    frames = x[: n * hop].reshape(n, hop)
    all_rms_db = 20.0 * np.log10(np.sqrt(np.mean(frames * frames, axis=1)) + 1e-12)
    speech_dyn_db = round(float(np.percentile(all_rms_db, 90) - np.percentile(all_rms_db, 20)), 1)

    win = np.hanning(hop).astype(np.float32)
    spec = np.abs(np.fft.rfft(frames * win, axis=1)) ** 2
    freqs = np.fft.rfftfreq(hop, 1.0 / sr)
    hi_mask = (freqs >= 3000) & (freqs <= 10000)
    hi_pow = spec[:, hi_mask] + 1e-20
    scale = float(np.sum(win) ** 2) * 0.25
    hi_rms_db = 10.0 * np.log10(np.sum(hi_pow, axis=1) / scale + 1e-12)

    m14 = (freqs >= 13500) & (freqs <= 15000)
    m17 = (freqs >= 17000) & (freqs <= 18500)
    b14_frames = 10.0 * np.log10(np.sum(spec[:, m14], axis=1) / scale + 1e-12)
    b17_frames = 10.0 * np.log10(np.sum(spec[:, m17], axis=1) / scale + 1e-12)
    b14_db = float(np.percentile(b14_frames, 90))
    b17_db = float(np.percentile(b17_frames, 90))
    m20 = (freqs >= 20300) & (freqs <= 22000)
    b20_frames = 10.0 * np.log10(np.sum(spec[:, m20], axis=1) / scale + 1e-12)
    b20_db = float(np.percentile(b20_frames, 90))

    bin_freqs = list(range(13000, 22000, 500))
    bin_dbs: list[float] = []
    for f0 in bin_freqs:
        mk = (freqs >= f0) & (freqs < f0 + 500)
        if np.any(mk):
            p_mean = float(np.mean(spec[:, mk])) / scale
            bin_dbs.append(10.0 * math.log10(max(p_mean, 1e-18)))
        else:
            bin_dbs.append(-99.0)

    detected_xover = 0
    idx_15000 = bin_freqs.index(15000)
    idx_18000 = bin_freqs.index(18000)
    idx_18500 = bin_freqs.index(18500)
    for idx in range(2, len(bin_freqs)):
        f_curr = bin_freqs[idx]
        if not (14500 <= f_curr <= 21000):
            continue
        if bin_dbs[idx - 2] > -85.0 and (
            (bin_dbs[idx - 2] - bin_dbs[idx] >= 15.0)
            or (bin_dbs[idx - 1] - bin_dbs[idx] >= 10.0)
        ):
            j = idx - 1
            while j >= 1 and (bin_dbs[j - 1] - bin_dbs[j] >= 1.5):
                j -= 1
            if (
                f_curr >= 20000
                and bin_freqs[j] >= 19000
                and (bin_dbs[idx_15000] - bin_dbs[idx_18500] <= 10.5)
                and (bin_dbs[idx_18000] - bin_dbs[idx_18500] <= 2.5)
            ):
                detected_xover = 18200
            else:
                detected_xover = max(13800, min(15800, bin_freqs[j] - 1200))
            break

    k = max(2, int(n * 0.15))
    q_idx = np.argsort(hi_rms_db)[:k]
    noise_db = float(np.median(hi_rms_db[q_idx]))
    q_pow = hi_pow[q_idx]
    flatness = float(np.median(np.exp(np.mean(np.log(q_pow), axis=1)) / np.mean(q_pow, axis=1)))
    return round(noise_db, 1), round(flatness, 3), side_mid_db, speech_dyn_db, round(b14_db, 1), round(b17_db, 1), round(b20_db, 1), detected_xover


def analyze_signal(source: Path, duration: float = 0.0, channels: int = 2) -> dict[str, Any]:
    """Analyze signal metrics, 50/60 Hz hum, L/R balance, HF deficit, phase, LUFS, and True Peak."""
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise RuntimeError("Không tìm thấy FFmpeg. Hãy cài FFmpeg và thêm vào PATH.")

    cmd = [ffmpeg, "-hide_banner", "-nostdin"]
    if duration > 180.0:
        start = max(0.0, duration / 2.0 - 30.0)
        cmd += ["-ss", f"{start:.1f}", "-t", "60"]

    is_stereo = channels == 2
    if is_stereo:
        filter_complex = (
            "[0:a:0]asplit=9[m][b50][b60][b85][lo][md][hi][air][ph];"
            "[m]astats=metadata=0:reset=0,ebur128=peak=true[o0];"
            "[b50]bandpass=f=50:width_type=q:w=15,astats=metadata=0:reset=0[o1];"
            "[b60]bandpass=f=60:width_type=q:w=15,astats=metadata=0:reset=0[o2];"
            "[b85]bandpass=f=85:width_type=q:w=10,astats=metadata=0:reset=0[o3];"
            "[lo]bandpass=f=110:width_type=q:w=0.8,astats=metadata=0:reset=0[o4];"
            "[md]bandpass=f=900:width_type=q:w=0.6,astats=metadata=0:reset=0[o5];"
            "[hi]bandpass=f=6000:width_type=q:w=0.7,astats=metadata=0:reset=0[o6];"
            "[air]bandpass=f=19000:width_type=q:w=12,astats=metadata=0:reset=0[o7];"
            "[ph]asetnsamples=n=8192,aphasemeter=video=0,ametadata=mode=print:key=lavfi.aphasemeter.phase[o8]"
        )
        maps = [
            "-map", "[o0]", "-map", "[o1]", "-map", "[o2]", "-map", "[o3]",
            "-map", "[o4]", "-map", "[o5]", "-map", "[o6]", "-map", "[o7]",
            "-map", "[o8]",
        ]
    else:
        filter_complex = (
            "[0:a:0]asplit=8[m][b50][b60][b85][lo][md][hi][air];"
            "[m]astats=metadata=0:reset=0,ebur128=peak=true[o0];"
            "[b50]bandpass=f=50:width_type=q:w=15,astats=metadata=0:reset=0[o1];"
            "[b60]bandpass=f=60:width_type=q:w=15,astats=metadata=0:reset=0[o2];"
            "[b85]bandpass=f=85:width_type=q:w=10,astats=metadata=0:reset=0[o3];"
            "[lo]bandpass=f=110:width_type=q:w=0.8,astats=metadata=0:reset=0[o4];"
            "[md]bandpass=f=900:width_type=q:w=0.6,astats=metadata=0:reset=0[o5];"
            "[hi]bandpass=f=6000:width_type=q:w=0.7,astats=metadata=0:reset=0[o6];"
            "[air]bandpass=f=19000:width_type=q:w=12,astats=metadata=0:reset=0[o7]"
        )
        maps = [
            "-map", "[o0]", "-map", "[o1]", "-map", "[o2]", "-map", "[o3]",
            "-map", "[o4]", "-map", "[o5]", "-map", "[o6]", "-map", "[o7]",
        ]

    cmd += ["-i", str(source), "-filter_complex", filter_complex, *maps, "-f", "null", "-"]
    with ThreadPoolExecutor(max_workers=2) as ana_ex:
        noise_fut = ana_ex.submit(_estimate_noise_profile, source, duration, channels)
        res = subprocess.run(
            cmd,
            capture_output=True, text=True, encoding="utf-8", errors="replace",
            creationflags=_SUBPROCESS_FLAGS,
        )
        if res.returncode:
            raise RuntimeError(res.stderr.strip() or "FFmpeg astats/ebur128 phân tích thất bại")
        noise_hi_db, noise_flatness, side_mid_db, speech_dyn_db, b14_db, b17_db, b20_db, detected_xover = noise_fut.result()

    log = res.stderr or ""
    blocks = _split_astats_blocks(log)
    main_blk = blocks[0] if len(blocks) > 0 else log
    b50_blk = blocks[1] if len(blocks) > 1 else ""
    b60_blk = blocks[2] if len(blocks) > 2 else ""
    b85_blk = blocks[3] if len(blocks) > 3 else ""
    lo_blk = blocks[4] if len(blocks) > 4 else ""
    md_blk = blocks[5] if len(blocks) > 5 else ""
    hi_blk = blocks[6] if len(blocks) > 6 else ""
    air_blk = blocks[7] if len(blocks) > 7 else ""

    peak_main = _extract_stat(main_blk, r"Peak level dB:\s*([-+]?\d+(?:\.\d+)?|-?inf|nan)", -99.0)
    rms_main = _extract_stat(main_blk, r"RMS level dB:\s*([-+]?\d+(?:\.\d+)?|-?inf|nan)", -99.0)
    rms_50 = _extract_stat(b50_blk, r"RMS level dB:\s*([-+]?\d+(?:\.\d+)?|-?inf|nan)", -99.0)
    rms_60 = _extract_stat(b60_blk, r"RMS level dB:\s*([-+]?\d+(?:\.\d+)?|-?inf|nan)", -99.0)
    rms_85 = _extract_stat(b85_blk, r"RMS level dB:\s*([-+]?\d+(?:\.\d+)?|-?inf|nan)", -99.0)
    rms_low = _extract_stat(lo_blk, r"RMS level dB:\s*([-+]?\d+(?:\.\d+)?|-?inf|nan)", -99.0)
    rms_mid = _extract_stat(md_blk, r"RMS level dB:\s*([-+]?\d+(?:\.\d+)?|-?inf|nan)", -99.0)
    rms_high = _extract_stat(hi_blk, r"RMS level dB:\s*([-+]?\d+(?:\.\d+)?|-?inf|nan)", -99.0)
    rms_air = _extract_stat(air_blk, r"RMS level dB:\s*([-+]?\d+(?:\.\d+)?|-?inf|nan)", -99.0)

    ref_low = max(rms_85, rms_main - 22.0)
    hum_50 = rms_50 > -40.0 and rms_50 > (ref_low + 12.0)
    hum_60 = rms_60 > -40.0 and rms_60 > (ref_low + 12.0)
    crest_db = (peak_main - rms_main) if (peak_main > -90.0 and rms_main > -90.0) else 0.0

    phase_vals = [float(x) for x in re.findall(r"lavfi\.aphasemeter\.phase=([-+]?\d+(?:\.\d+)?)", log)]
    phase_corr = sum(phase_vals) / len(phase_vals) if phase_vals else 1.0
    phase_inverted = is_stereo and phase_corr < -0.25

    rms_l, rms_r = _extract_lr_rms(main_blk)
    lr_diff = (rms_l - rms_r) if (rms_l is not None and rms_r is not None) else 0.0
    cliff_16 = b14_db - b17_db
    cliff_19 = b17_db - b20_db
    cliff_db = max(cliff_16, cliff_19)
    has_16k_cut = (
        (b14_db > max(-78.0, rms_main - 56.0) and cliff_16 >= 18.0)
        or (b14_db > -82.0 and cliff_16 >= 26.0)
    )
    has_19k_cut = (
        (b17_db > max(-76.0, rms_main - 58.0) and cliff_19 >= 14.0)
        or (b17_db > -82.0 and cliff_19 >= 22.0)
    )
    has_13k_cut = rms_high > max(-42.0, rms_main - 16.0) and b14_db < -95.0 and b17_db < -95.0
    hf_cutoff = has_16k_cut or has_19k_cut or has_13k_cut
    if has_16k_cut:
        hf_cutoff_hz = 16000
    elif has_19k_cut:
        hf_cutoff_hz = 19800
    elif has_13k_cut:
        hf_cutoff_hz = 13500
    else:
        hf_cutoff_hz = 0
    is_noisy_speech = (
        rms_mid > -65.0
        and rms_low < (rms_mid - 6.0)
        and (channels == 1 or side_mid_db < -16.0)
        and speech_dyn_db > 12.0
        and noise_hi_db >= -45.0
        and noise_flatness >= 0.22
    )

    integrated_lufs = _extract_stat(log, r"I:\s*([-+]?\d+(?:\.\d+)?)\s*LUFS", -99.0)
    true_peak_db = _extract_stat(log, r"True peak:\s*Peak:\s*([-+]?\d+(?:\.\d+)?)\s*dBFS", -99.0)
    lra_lu = _extract_stat(log, r"LRA:\s*([-+]?\d+(?:\.\d+)?)\s*LU", 5.0)
    plr_db = (true_peak_db - integrated_lufs) if (true_peak_db > -90.0 and integrated_lufs > -60.0) else 0.0

    return {
        "dc_offset": _extract_stat(main_blk, r"DC offset:\s*([-+]?\d+(?:\.\d+)?|-?inf|nan)", 0.0),
        "peak_db": peak_main,
        "rms_db": rms_main,
        "crest_db": crest_db,
        "rms_trough_db": _extract_stat(main_blk, r"RMS t(?:h)?rough dB:\s*([-+]?\d+(?:\.\d+)?|-?inf|nan)", -99.0),
        "noise_floor_db": _extract_stat(main_blk, r"Noise floor dB:\s*([-+]?\d+(?:\.\d+)?|-?inf|nan)", -99.0),
        "flat_factor": _extract_stat(main_blk, r"Flat factor:\s*([-+]?\d+(?:\.\d+)?|-?inf|nan)", 0.0),
        "integrated_lufs": integrated_lufs,
        "true_peak_db": true_peak_db,
        "lra_lu": round(lra_lu, 1),
        "plr_db": round(plr_db, 1),
        "hum_50": hum_50,
        "hum_60": hum_60,
        "rms_low_db": rms_low,
        "rms_mid_db": rms_mid,
        "rms_high_db": rms_high,
        "rms_air_db": rms_air,
        "hf_cutoff": hf_cutoff,
        "hf_cutoff_hz": hf_cutoff_hz,
        "sr_xover_hz": detected_xover,
        "hf_cliff_db": round(cliff_db, 1),
        "phase_corr": phase_corr,
        "phase_inverted": phase_inverted,
        "rms_left_db": rms_l,
        "rms_right_db": rms_r,
        "lr_diff_db": lr_diff,
        "noise_hi_db": noise_hi_db,
        "noise_flatness": noise_flatness,
        "side_mid_db": side_mid_db,
        "speech_dyn_db": speech_dyn_db,
        "is_noisy_speech": is_noisy_speech,
    }




def _stream_whole_file_ph_and_psd(ffmpeg: str, path: Path) -> tuple[Any, Any] | None:
    """Stream whole file at 48 kHz stereo and compute 1s 32k-FFT peak-hold (max L/R) + Welch PSD."""
    import numpy as np

    nfft_pk = 32768
    step_pk = 48000
    hop_w = 16384
    win_pk = np.hanning(nfft_pk).astype(np.float32)
    scale_pk = (float(np.sum(win_pk)) ** 2) * 0.25
    win_w = np.hanning(hop_w).astype(np.float32)
    scale_w = (float(np.sum(win_w)) ** 2) * 0.25

    cmd = [
        ffmpeg, "-hide_banner", "-nostdin", "-v", "error",
        "-i", str(path), "-map", "0:a:0", "-vn",
        "-ar", "48000", "-ac", "2", "-f", "f32le", "pipe:1",
    ]
    proc = subprocess.Popen(
        cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, creationflags=_SUBPROCESS_FLAGS
    )
    ph: Any = None
    psd_sum: Any = None
    n_w_frames = 0
    buf_pk = np.zeros((0, 2), dtype=np.float32)
    buf_w = np.zeros((0, 2), dtype=np.float32)
    chunk_bytes = step_pk * 30 * 2 * 4

    try:
        assert proc.stdout is not None
        while True:
            raw = proc.stdout.read(chunk_bytes)
            if not raw:
                break
            n_samp = len(raw) // 8
            if n_samp <= 0:
                continue
            arr = np.frombuffer(raw[: n_samp * 8], dtype=np.float32).reshape(-1, 2)

            arr_pk = np.concatenate([buf_pk, arr], axis=0) if len(buf_pk) else arr
            nw = (len(arr_pk) - nfft_pk) // step_pk + 1 if len(arr_pk) >= nfft_pk else 0
            if nw > 0:
                idx_mat = (np.arange(nw)[:, None] * step_pk) + np.arange(nfft_pk)[None, :]
                p_l = np.abs(np.fft.rfft(arr_pk[idx_mat, 0] * win_pk, axis=1)) ** 2
                p_r = np.abs(np.fft.rfft(arr_pk[idx_mat, 1] * win_pk, axis=1)) ** 2
                pk = np.maximum(np.max(p_l, axis=0), np.max(p_r, axis=0)) / scale_pk
                ph = pk if ph is None else np.maximum(ph, pk)
                buf_pk = arr_pk[nw * step_pk :]
            else:
                buf_pk = arr_pk

            arr_w = np.concatenate([buf_w, arr], axis=0) if len(buf_w) else arr
            nf = len(arr_w) // hop_w
            if nf > 0:
                wl = arr_w[: nf * hop_w, 0].reshape(nf, hop_w) * win_w
                wr = arr_w[: nf * hop_w, 1].reshape(nf, hop_w) * win_w
                pw = 0.5 * (
                    np.sum(np.abs(np.fft.rfft(wl, axis=1)) ** 2, axis=0)
                    + np.sum(np.abs(np.fft.rfft(wr, axis=1)) ** 2, axis=0)
                ) / scale_w
                psd_sum = pw if psd_sum is None else (psd_sum + pw)
                n_w_frames += nf
                buf_w = arr_w[nf * hop_w :]
            else:
                buf_w = arr_w
    finally:
        try:
            if proc.stdout is not None:
                proc.stdout.close()
        except Exception:
            pass
        proc.wait()

    if ph is None or psd_sum is None or n_w_frames < 2:
        return None
    return ph, psd_sum / float(n_w_frames)


def compare_spectral_profiles(before: dict[str, Any], after: dict[str, Any]) -> dict[str, Any]:
    """Compare coarse low/mid/high spectral energy before and after processing.

    The values come from the same 48 kHz analysis used by the pipeline, so the
    result is inexpensive to compute and remains useful for short tracks. It
    is a guard against a master that changes the tonal balance much more than
    the selected processing level intends.
    """

    band_keys = ("rms_low_db", "rms_mid_db", "rms_high_db")
    deltas: dict[str, float] = {}
    for key in band_keys:
        b_val = float(before.get(key, -99.0) or -99.0)
        a_val = float(after.get(key, -99.0) or -99.0)
        deltas[key] = round(a_val - b_val, 2)
    max_abs_db = round(max((abs(value) for value in deltas.values()), default=0.0), 2)
    low_delta = abs(deltas["rms_low_db"])
    high_delta = abs(deltas["rms_high_db"])
    overprocessed = bool(max_abs_db >= 8.0 or (low_delta >= 6.0 and high_delta >= 6.0))
    if max_abs_db < 2.0:
        severity = "light"
    elif max_abs_db < 5.0:
        severity = "balanced"
    else:
        severity = "strong"
    return {
        "band_deltas_db": deltas,
        "max_abs_db": max_abs_db,
        "severity": severity,
        "overprocessed": overprocessed,
        "hf_cutoff_changed": bool(before.get("hf_cutoff")) != bool(after.get("hf_cutoff")),
    }




def detect_effective_bit_depth(source: Path, declared_bits: int, duration: float = 0.0) -> tuple[int, str]:
    """Audit LSB variance on 24/32-bit lossless files to catch zero-padded 16-bit Fake Hi-Res."""
    bits = declared_bits or 16
    if bits < 24:
        return bits, f"{bits}-bit"
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        return bits, f"{bits}-bit"
    try:
        import numpy as np

        cmd = [ffmpeg, "-hide_banner", "-nostdin", "-v", "error"]
        if duration > 20.0:
            cmd += ["-ss", f"{max(0.0, duration * 0.5 - 7.5):.2f}", "-t", "15"]
        else:
            cmd += ["-t", "15"]
        cmd += ["-i", str(source), "-map", "0:a:0", "-vn", "-ac", "2", "-f", "s32le", "pipe:1"]
        res = subprocess.run(cmd, capture_output=True, creationflags=_SUBPROCESS_FLAGS)
        if res.returncode or not res.stdout:
            return bits, f"{bits}-bit"
        pcm = np.frombuffer(res.stdout, dtype="<i4")
        if len(pcm) == 0:
            return bits, f"{bits}-bit"
        vals = (pcm >> 8) if bits == 24 else pcm
        used_mask = int(np.bitwise_or.reduce(vals.astype(np.uint32)))
        tz = (used_mask & -used_mask).bit_length() - 1 if used_mask != 0 else bits
        eff_bits = max(0, bits - tz)
        if tz >= 8 and eff_bits <= 16:
            return eff_bits, f"{eff_bits}-bit thật (độn 0 vào {bits}-bit / Fake Hi-Res)"
        if tz > 0:
            return eff_bits, f"{eff_bits}-bit hiệu dụng / {bits}-bit"
        return bits, f"{bits}-bit thật (đủ LSB)"
    except Exception:
        return bits, f"{bits}-bit"


def compute_dr14(source: Path, duration: float = 0.0) -> tuple[int, str]:
    """Compute official DR14 Dynamic Range (3s blocks, top-20% RMS, 2nd-highest peak)."""
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        return 0, "DR? (thiếu FFmpeg)"
    try:
        import numpy as np

        sr = 48000
        block_samples = 3 * sr  # 144,000 samples per 3s block
        if duration > 300.0:
            chunks = []
            for frac in (0.20, 0.50, 0.80):
                ss = max(0.0, duration * frac - 30.0)
                res = subprocess.run(
                    [ffmpeg, "-hide_banner", "-nostdin", "-v", "error", "-ss", f"{ss:.2f}", "-t", "60",
                     "-i", str(source), "-map", "0:a:0", "-vn", "-ac", "2", "-ar", str(sr), "-f", "f32le", "pipe:1"],
                    capture_output=True, creationflags=_SUBPROCESS_FLAGS,
                )
                if res.returncode == 0 and res.stdout:
                    chunks.append(np.frombuffer(res.stdout, dtype="<f4"))
            pcm = np.concatenate(chunks) if chunks else np.zeros(0, dtype=np.float32)
        else:
            res = subprocess.run(
                [ffmpeg, "-hide_banner", "-nostdin", "-v", "error", "-i", str(source),
                 "-map", "0:a:0", "-vn", "-ac", "2", "-ar", str(sr), "-f", "f32le", "pipe:1"],
                capture_output=True, creationflags=_SUBPROCESS_FLAGS,
            )
            pcm = np.frombuffer(res.stdout, dtype="<f4") if (res.returncode == 0 and res.stdout) else np.zeros(0, dtype=np.float32)

        frames = (len(pcm) // 2)
        n_blocks = frames // block_samples
        if n_blocks < 1:
            return 0, "DR? (quá ngắn)"
        stereo = pcm[: n_blocks * block_samples * 2].reshape(n_blocks, block_samples, 2)
        drs: list[float] = []
        k = max(1, int(round(0.2 * n_blocks)))
        for ch_i in range(2):
            blk = stereo[:, :, ch_i]
            rms = np.sqrt(np.mean(blk * blk, axis=1))
            peaks = np.max(np.abs(blk), axis=1)
            rms_sorted = np.sort(rms)
            r_bar = float(np.sqrt(np.mean(rms_sorted[-k:] ** 2)))
            p_sorted = np.sort(peaks)
            p_hat = float(p_sorted[-2]) if n_blocks >= 2 else float(p_sorted[-1])
            if r_bar > 1e-9 and p_hat > 1e-9:
                drs.append(20.0 * math.log10(p_hat / r_bar))
        if not drs:
            return 0, "DR0"
        dr_val = int(round(sum(drs) / len(drs)))
        rating = "Rộng / Audiophile" if dr_val >= 12 else ("Cân bằng" if dr_val >= 8 else "Nén mạnh")
        return dr_val, f"DR{dr_val} ({rating})"
    except Exception:
        return 0, "DR?"


def verify_flac_integrity(path: Path) -> tuple[bool, str]:
    """Verify FLAC stream & embedded MD5 (via flac -t or ffmpeg full decode)."""
    if path.suffix.lower() != ".flac":
        return True, ""
    flac_bin = shutil.which("flac")
    if flac_bin:
        res = subprocess.run(
            [flac_bin, "-t", "--silent", str(path)],
            capture_output=True, text=True, encoding="utf-8", errors="replace",
            creationflags=_SUBPROCESS_FLAGS,
        )
        if res.returncode == 0:
            return True, "FLAC MD5 OK"
        return False, (res.stderr or "").strip() or "FLAC MD5/stream corrupt"
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg:
        res = subprocess.run(
            [ffmpeg, "-hide_banner", "-v", "error", "-i", str(path), "-f", "null", "-"],
            capture_output=True, text=True, encoding="utf-8", errors="replace",
            creationflags=_SUBPROCESS_FLAGS,
        )
        if res.returncode == 0:
            return True, "FLAC decode OK"
        return False, (res.stderr or "").strip() or "FLAC decode error"
    return True, ""


def format_audio_inspection(source: Path) -> str:
    """Return a concise multi-line technical summary of an audio file."""
    info = inspect_audio(source)
    sr = int(info.get("sample_rate") or 44100)
    ch = int(info.get("channels") or 2)
    dur = float(info.get("duration") or 0.0)
    codec = str(info.get("codec") or "unknown")
    bits = int(info.get("bits_per_sample") or 0)
    eff_bits, bit_label = detect_effective_bit_depth(source, bits or 16, dur)
    sig = analyze_signal(source, dur, ch)
    cutoff = int(sig.get("hf_cutoff_hz") or 0)
    dr = float(sig.get("crest_db") or 0.0)
    tp = float(sig.get("true_peak_db") or 0.0)
    lufs = float(sig.get("integrated_lufs") or sig.get("rms_db") or 0.0)
    _, dr14_label = compute_dr14(source, dur)
    stereo_line = ""
    if ch == 2:
        phase_corr = float(sig.get("phase_corr", 1.0))
        side_mid = float(sig.get("side_mid_db", -99.0))
        stereo_line = f"\nStereo: Phase={phase_corr:+.2f} | Side/Mid={side_mid:+.1f} dB"
    integrity_line = ""
    if source.suffix.lower() == ".flac" and source.is_file() and source.stat().st_size <= 250 * 1024 * 1024:
        ok_flac, flac_msg = verify_flac_integrity(source)
        if flac_msg:
            integrity_line = f"\nToàn vẹn: {flac_msg}" if ok_flac else f"\nToàn vẹn: LỖI ({flac_msg})"
    tag_line = ""
    try:
        import ai_tagger

        if ai_tagger.is_available():
            tag = ai_tagger.classify_audio(source, duration_sec=dur)
            if tag:
                tag_line = f"\nThể loại (YAMNet): {tag.get('genre', 'general')} ({tag.get('top_labels', '')})"
    except Exception:
        pass
    lossy_flag = "Lossy / Bị cắt dải" if sig.get("hf_cutoff") else "Lossless / Đủ dải"
    auth_line = ""
    try:
        import smart_triage

        auth = smart_triage.classify_authenticity(info, sig, effective_bits=eff_bits)
        auth_line = f"\nXác thực nguồn: {auth['label_vi']}"
    except Exception:
        pass
    dj_line = ""
    try:
        import smart_dj

        dj = smart_dj.analyze_bpm_and_key(source, max_sec=45.0)
        if dj.get("label"):
            dj_line = f"\nNhịp & Tông (DJ): {dj['label']}"
    except Exception:
        pass
    return (
        f"Tệp: {source.name}\n"
        f"Codec: {codec} | {sr} Hz | {ch} kênh | {bit_label} | {dur:.1f}s\n"
        f"Phổ cắt (Cutoff): {cutoff} Hz ({lossy_flag})\n"
        f"Crest Factor: {dr:.1f} dB | {dr14_label} | Loudness: {lufs:.1f} LUFS | True Peak: {tp:.2f} dBTP"
        f"{auth_line}"
        f"{dj_line}"
        f"{stereo_line}"
        f"{integrity_line}"
        f"{tag_line}"
    )


