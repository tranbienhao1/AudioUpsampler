from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from functools import lru_cache
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
from typing import Any, Callable, Iterable

SUPPORTED_EXTENSIONS: frozenset[str] = frozenset({
    ".mp3", ".wav", ".flac", ".m4a", ".aac", ".ogg",
    ".opus", ".wma", ".aiff", ".aif", ".alac",
})

OUTPUT_FORMATS: dict[str, dict[str, str]] = {
    "flac16": {"ext": "flac", "label": "FLAC 16-bit (Nhẹ ~45%)"},
    "flac24": {"ext": "flac", "label": "FLAC 24-bit (Hi-Res)"},
    "m4a": {"ext": "m4a", "label": "AAC 256k (Rất gọn)"},
    "opus": {"ext": "opus", "label": "Opus 192k (Siêu gọn)"},
}
FORMAT_LABEL_TO_KEY: dict[str, str] = {v["label"]: k for k, v in OUTPUT_FORMATS.items()}

RNNOISE_MODEL_PATH = Path(__file__).with_name("models") / "rnnoise.rnnn"

POST_LIMITER_FILTER = "alimiter=limit=0.8913:level=disabled"


def _build_true_peak_limiter(final_rate: int, output_format: str, use_soxr: bool) -> str:
    """4x-oversampled True Peak limiter guaranteeing <= -1.0 dBTP without inter-sample clipping."""
    os_rate = min(384000, max(176400, final_rate * 4))
    res_opt = "resampler=soxr:precision=20" if use_soxr else "resampler=swr"
    down = f"aresample={final_rate}:{res_opt}"
    if output_format == "flac16":
        down += ":osf=s16:dither_method=triangular_hp"
    return (
        f"aresample={os_rate}:{res_opt},"
        "alimiter=limit=0.832:attack=1.5:release=50:level=disabled,"
        f"{down}"
    )
ENHANCE_POST_FILTER = (
    "crystalizer=i=1.2:c=1,"
    "aexciter=level_in=1:level_out=1:amount=0.5:drive=3.5:blend=0:freq=9000:ceil=20000"
)
_AIR_EXT_BRANCH = (
    "asplit=2[dry][src_air];"
    "[src_air]highpass=f=7500:poles=2,lowpass=f=13500:poles=2,lowpass=f=13500:poles=2,"
    "aexciter=level_in=1:level_out=1:amount=6.0:drive=9.0:blend=0:freq=7500:ceil=20000:listen=1,"
    "firequalizer=gain_entry='entry(0,-90);entry(15400,-90);entry(16200,6);entry(17200,2);entry(18500,-4);entry(20000,-12);entry(21500,-22);entry(23000,-42)':delay=0.02,"
    "volume=+1.0dB[air];"
    "[dry][air]amix=inputs=2:normalize=0:duration=first"
)

CLEAN_PRESETS: dict[str, str] = {
    "off": "",
    "auto": "",
    "master_ai": "",
    "stem_hq": "",
    "stem_roformer": "",
    "stem_pro": "",
    "stem_demucs": "",
    "musical_4stem": "",
    "restore_pro": "",
    "dereverb": "",
    "ai": "",
    "deep": "",
    "ai_novasr": "",
    "ai_apbwe": "",
    "ai_apollo": "",
    "ai_sr": "",
    "dj": (
        "highpass=f=28:poles=2,afftdn=nr=14:nf=-30:tn=1,"
        "equalizer=f=280:t=q:w=1.4:g=-1.5,"
        "equalizer=f=3800:t=q:w=2.0:g=-1.5,"
        "treble=g=1.5:f=12000:t=q:w=0.7"
    ),
    "master": (
        "highpass=f=25:poles=2,afftdn=nr=14:nf=-30:tn=1,"
        "mcompand='0.01,0.12 6 -45/-45,-25/-25,-12/-16,0/-6 200 | "
        "0.008,0.1 6 -45/-45,-24/-24,-10/-13,0/-5 4000 | "
        "0.004,0.08 6 -45/-45,-22/-22,-10/-14,0/-6 20000'"
    ),
    "music": "highpass=f=20:poles=2,afftdn=nr=20:nf=-26:tn=1",
    "enhance": "highpass=f=20:poles=2,afftdn=nr=20:nf=-26:tn=1",
    "hiss": "",
    "voice": "",
    "vinyl": (
        "highpass=f=25:poles=2,adeclick=t=2,adeclip,"
        "afftdn=nr=20:nf=-24:tn=1,anlmdn=s=0.00015:p=0.002:r=0.006"
    ),
}

CLEAN_LABEL_TO_KEY: dict[str, str] = {
    "Tắt": "off",
    "Tự động (Thông minh)": "auto",
    "AI Master Toàn Diện (Ensemble + DeReverb + DFNet3 + NovaSR 23k)": "master_ai",
    "Tách AI Kép Ensemble (KimVocal2 + Voc_FT + DFNet3)": "stem_hq",
    "Tách AI SOTA Mel-Band RoFormer (Siêu sạch)": "stem_roformer",
    "Tách AI Vocal + Beat (Xử lý riêng từng lớp)": "stem_pro",
    "Tách AI 4 lớp Demucs v4 (Vocal/Drums/Bass/Other)": "stem_demucs",
    "AI Master 4 lớp Demucs v4 (Trống sắc + Đàn rộng + Vocal ấm)": "musical_4stem",
    "Phục chế toàn diện (DeepFilterNet3 48k + Bass Mono)": "restore_pro",
    "Khử vang phòng AI (De-Reverb HQ)": "dereverb",
    "Khử nhiễu AI (RNNoise)": "ai",
    "Khử nhiễu cực mạnh (AI + FFT 3 tầng)": "deep",
    "Tái tạo AI Siêu tốc 48k (NovaSR)": "ai_novasr",
    "Tái tạo Chi tiết Pha+Biên độ (AP-BWE 48k)": "ai_apbwe",
    "Phục hồi Nhạc Nén AI (Apollo Universal 44.1k)": "ai_apollo",
    "Tái tạo AI Super-Res (FlashSR)": "ai_sr",
    "DJ / Live Set (Bass Mono + EQ sạch)": "dj",
    "Studio Multiband 3 dải (Trầm/Trung/Cao)": "master",
    "Nhạc sạch": "music",
    "Tăng chi tiết & Sáng âm": "enhance",
    "Khử rè & ù điện": "hiss",
    "Giọng nói / Podcast": "voice",
    "Phục chế bản thu cũ": "vinyl",
}

CLEAN_DESCRIPTIONS: dict[str, str] = {
    "off": "Chỉ upsample thuần túy bằng bộ lọc độ chính xác cao, không can thiệp tín hiệu.",
    "auto": "Thông minh & Nhạc tính tự động: tự sửa lỗi, tái tạo chi tiết AP-BWE (<=15p) / NovaSR (DJ set) + tăng độ nét vi chi tiết, độ ấm analog & không gian phòng thu.",
    "master_ai": "Chế độ AI mạnh nhất: Tách kép (Kim2+VocFT) -> Khử vang & DFNet3 48k cho Vocal -> MonoBass Beat -> Tái tạo 23kHz bằng NovaSR.",
    "stem_hq": "Tách Vocal/Beat bằng 2 mô hình AI song song (Kim_Vocal_2 + Voc_FT), khử vang nhẹ + lọc DeepFilterNet3 48kHz trên Vocal, giữ nguyên Beat sạch.",
    "stem_roformer": "Dùng AI SOTA Mel-Band RoFormer Student (208 MB) tách Vocal/Beat siêu sạch ít lọt hi-hat + lọc DeepFilterNet3 48kHz cho Vocal.",
    "stem_pro": "Dùng AI Kim_Vocal_2 tách riêng Vocal (lọc FFT mạnh + Gate + De-Esser) & Beat (cắt đục 220Hz + FFT) rồi trộn lại.",
    "stem_demucs": "Dùng AI Demucs v4 tách riêng 4 lớp (Vocal / Drums / Bass Mono / Nhạc cụ) để xử lý độc lập rồi trộn lại.",
    "musical_4stem": "AI Master 4 lớp Demucs v4: Trống & Bass giữ khô 100% + tăng độ nảy trống, Đàn/Synth rộng 3D + Room IR, Vocal ấm + Plate IR + AP-BWE/NovaSR.",
    "restore_pro": "Chuỗi toàn diện: De-Reverb AI + DeepFilterNet3 AI 48kHz + Cắt lặng + Bass Mono.",
    "dereverb": "Dùng AI Reverb_HQ_By_FoxJoy xóa tiếng vang/dội phòng, giữ nguyên chất giọng và nhạc cụ khô sạch.",
    "ai": "Khử nhiễu 2 tầng: FFT (-26 dB) + mạng nơ-ron RNNoise (mix 0.95) + limiter.",
    "deep": "Khử nhiễu 3 tầng cực mạnh (FFT nr=28 + AI RNNoise 1.0 + FFT nr=14) giảm tới ~40 dB nhiễu.",
    "ai_novasr": "Dùng AI NovaSR (ONNX DirectML ~10x realtime) tái tạo dải 15-23 kHz mượt tự nhiên, phù hợp cả bài lẻ lẫn DJ set dài.",
    "ai_apbwe": "Dùng AI AP-BWE (113 MB, dự đoán cả Pha + Biên độ ở 48 kHz) tái tạo vi chi tiết dải cao 15-22 kHz sắc nét, tách bạch.",
    "ai_apollo": "Dùng AI Apollo Universal (ONNX DirectML, chuyên nhạc nén MP3/AAC/Opus) khử lỗi nén và tái tạo hài âm nhạc cụ & vocal toàn dải mượt tự nhiên.",
    "ai_sr": "Làm sạch nhiễu nền rồi dùng FlashSR (ONNX) tái tạo dải tần cao bị cắt do nén.",
    "dj": "Cắt sub < 28 Hz, gom Bass < 120 Hz về Mono chắc gọn, giảm đục/chói gắt, mở dải sáng.",
    "master": "Nén đa băng tần 3 dải (Trầm/Trung/Cao) độc lập + Bass Mono < 120 Hz & mở rộng stereo.",
    "music": "Lọc hạ âm 20 Hz, giảm nhiễu nền sạch sẽ (-30 dB) + limiter chống clip.",
    "enhance": "Làm sạch nền (-30 dB) rồi tăng độ nét dải động (crystalizer) và hài âm cao (exciter).",
    "hiss": "Khử tiếng xì & ù nền mạnh 2 tầng (HP 35Hz + cắt đục 220Hz + FFT 28/10 + Gate + De-Esser + LP 16.5k).",
    "voice": "Cắt trầm < 80 Hz, khử nhiễu 2 tầng (FFT + AI RNNoise), giảm chói và cân bằng giọng nói.",
    "vinyl": "Phục chế băng/đĩa cũ: xóa lách tách mạnh, chống clip và lọc nhiễu đa tầng NLM.",
}

_SUBPROCESS_FLAGS = getattr(subprocess, "CREATE_NO_WINDOW", 0) if os.name == "nt" else 0


def _ffmpeg_filter_path(path: Path) -> str:
    return str(path.resolve()).replace("\\", "/").replace(":", "\\:")


def build_ai_denoise_filter(mix: float = 0.85) -> str | None:
    """Return an FFmpeg arnndn filter string when models/rnnoise.rnnn is present."""
    if not RNNOISE_MODEL_PATH.is_file():
        return None
    escaped = _ffmpeg_filter_path(RNNOISE_MODEL_PATH)
    return f"arnndn=m='{escaped}':mix={mix:.2f}"


def _kill_process_tree(proc: subprocess.Popen[Any]) -> None:
    """Terminate an FFmpeg process and any Chocolatey shim child processes on Windows."""
    if proc.poll() is not None:
        return
    if os.name == "nt":
        try:
            subprocess.run(
                ["taskkill", "/F", "/T", "/PID", str(proc.pid)],
                capture_output=True,
                creationflags=_SUBPROCESS_FLAGS,
                timeout=5,
            )
            return
        except Exception:
            pass
    try:
        proc.terminate()
    except OSError:
        pass


@lru_cache(maxsize=4)
def detect_soxr_support(ffmpeg: str | None = None) -> bool:
    """Return True if FFmpeg supports libsoxr in aresample."""
    ffmpeg_bin = ffmpeg or shutil.which("ffmpeg")
    if not ffmpeg_bin:
        return False
    res = subprocess.run(
        [
            ffmpeg_bin, "-hide_banner", "-nostdin", "-f", "lavfi",
            "-i", "anullsrc=r=44100:cl=stereo", "-t", "0.05",
            "-af", "aresample=48000:resampler=soxr", "-f", "null", "-",
        ],
        capture_output=True, text=True, encoding="utf-8", errors="replace",
        creationflags=_SUBPROCESS_FLAGS,
    )
    return res.returncode == 0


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
    for idx in range(2, len(bin_freqs)):
        f_curr = bin_freqs[idx]
        if not (14500 <= f_curr <= 21000):
            continue
        if bin_dbs[idx - 2] > -85.0 and (
            (bin_dbs[idx - 2] - bin_dbs[idx] >= 15.0)
            or (bin_dbs[idx - 1] - bin_dbs[idx] >= 10.0)
        ):
            j = idx - 1
            while j >= 1 and (bin_dbs[j - 1] - bin_dbs[j] >= 2.0):
                j -= 1
            detected_xover = max(14200, min(18500, bin_freqs[j] - 500))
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
    has_16k_cut = b14_db > max(-75.0, rms_main - 42.0) and cliff_16 >= 18.0
    has_19k_cut = b17_db > max(-72.0, rms_main - 44.0) and cliff_19 >= 18.0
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


def build_auto_filters(
    stats: dict[str, Any],
    normalize: bool = False,
    channels: int = 2,
    skip_denoise: bool = False,
) -> tuple[list[str], str]:
    """Build clean adaptive filters from phase, hum, L/R balance, and 3-band tonal tilt."""
    pre: list[str] = ["highpass=f=28:poles=2"]
    lufs = float(stats["integrated_lufs"])
    tp = float(stats["true_peak_db"])
    notes: list[str] = [f"in={lufs:.1f}LUFS", f"TP={tp:.1f}dB"]

    if channels == 2 and stats.get("phase_inverted"):
        pre.append("aeval='val(0)|-val(1)'")
        notes.append("phase_fix")

    if abs(float(stats["dc_offset"])) > 0.001:
        notes.append(f"DC={stats['dc_offset']:.4f}")

    if float(stats.get("flat_factor", 0.0)) > 0.0:
        pre.append("adeclip")
        notes.append("declip")

    if stats.get("hum_50"):
        pre.append("bandreject=f=50:width_type=q:w=25")
        notes.append("hum50")
    if stats.get("hum_60"):
        pre.append("bandreject=f=60:width_type=q:w=25")
        notes.append("hum60")

    rms_l = stats.get("rms_left_db")
    rms_r = stats.get("rms_right_db")
    lr_diff = float(stats.get("lr_diff_db", 0.0))
    if rms_l is not None and rms_r is not None and rms_l > -70.0 and rms_r > -70.0 and 2.0 <= abs(lr_diff) <= 10.0:
        atten = 10.0 ** (-min(6.0, abs(lr_diff)) / 20.0)
        if lr_diff > 0:
            pre.append(f"pan=stereo|c0={atten:.4f}*c0|c1=c1")
        else:
            pre.append(f"pan=stereo|c0=c0|c1={atten:.4f}*c1")
        notes.append(f"bal_LR({lr_diff:+.1f}dB)")

    if not normalize:
        if tp >= -0.2 or float(stats["peak_db"]) >= -0.3 or float(stats["flat_factor"]) > 0.0:
            headroom = max(-6.0, min(-0.5, -(tp + 1.0))) if tp > -90.0 else -0.8
            pre.append(f"volume={headroom:.2f}dB")
            notes.append(f"headroom={headroom:.1f}dB")

    r_lo = float(stats.get("rms_low_db", -99.0))
    r_md = float(stats.get("rms_mid_db", -99.0))
    r_hi = float(stats.get("rms_high_db", -99.0))
    if r_md > -65.0:
        if r_lo > r_md + 5.5:
            cut = max(-1.2, -(r_lo - r_md - 4.5) * 0.35)
            pre.append(f"equalizer=f=280:t=q:w=1.6:g={cut:.1f}")
            notes.append(f"eq_demud({cut:.1f}dB)")
        elif -70.0 < r_lo < r_md - 6.0:
            pre.append("equalizer=f=90:t=q:w=0.9:g=1.5")
            notes.append("eq_warm")

        if -70.0 < r_hi < r_md - 10.0:
            pre.append("treble=g=1.5:f=8000:t=q:w=0.7")
            notes.append("eq_bright")
        elif r_hi > r_md + 1.0:
            pre.extend(["treble=g=-1.5:f=9500:t=q:w=0.7", "deesser=i=0.25:m=0.3:f=0.5:s=o"])
            notes.append("eq_tame")

    if not skip_denoise:
        plr_db = float(stats.get("plr_db", 0.0))
        if float(stats.get("flat_factor", 0.0)) > 0.0 or (
            float(stats.get("crest_db", 0.0)) > 24.0 and plr_db < 14.0
        ):
            pre.append("adeclick")
        noise_hi = float(stats.get("noise_hi_db", -46.0))
        flatness = float(stats.get("noise_flatness", 0.3))
        if noise_hi < -54.0 or (plr_db >= 12.0 and noise_hi < -50.0):
            pass
        elif (plr_db >= 14.0 and noise_hi < -48.0) or flatness < 0.18:
            pre.append("afftdn=nr=6:nf=-46:tn=1")
            notes.append("denoise(light)")
        elif noise_hi < -42.0:
            pre.extend([
                "afftdn=nr=18:nf=-30:tn=1",
                "compand=attacks=0.015:decays=0.22:points=-80/-96|-50/-58|-38/-38|0/0",
            ])
            notes.append("denoise(medium)")
        elif noise_hi < -28.0:
            pre.extend([
                "afftdn=nr=24:nf=-24:tn=1",
                "compand=attacks=0.015:decays=0.22:points=-80/-100|-44/-58|-34/-34|0/0",
            ])
            notes.append("denoise(heavy)")
        else:
            pre.extend([
                "afftdn=nr=28:nf=-20:tn=1",
                "compand=attacks=0.015:decays=0.22:points=-80/-100|-42/-58|-32/-32|0/0",
                "afftdn=nr=10:nf=-34:tn=1",
            ])
            notes.append("denoise(extreme)")

    return pre, ", ".join(notes)


def _measure_loudnorm_pass1(source: Path, ffmpeg: str) -> dict[str, str] | None:
    """Measure exact EBU R128 parameters for linear 2-pass loudnorm."""
    cmd = [
        ffmpeg, "-hide_banner", "-nostdin", "-i", str(source),
        "-af", "loudnorm=I=-14:TP=-1.2:LRA=11:print_format=json",
        "-f", "null", "-",
    ]
    res = subprocess.run(
        cmd, capture_output=True, text=True, encoding="utf-8", errors="replace",
        creationflags=_SUBPROCESS_FLAGS,
    )
    if res.returncode:
        return None
    m = re.search(r"\{[^{}]*\"input_i\"[^{}]*\}", res.stderr or "", re.S)
    if not m:
        return None
    try:
        data = json.loads(m.group(0))
        keys = ("input_i", "input_tp", "input_lra", "input_thresh", "target_offset")
        out: dict[str, str] = {}
        for k in keys:
            val = float(data[k])
            if not math.isfinite(val):
                return None
            out[k] = str(data[k])
        return out
    except Exception:
        return None


def _build_linear_normalize_filter(
    stats: dict[str, Any],
    source: Path | None = None,
    ffmpeg: str | None = None,
) -> tuple[str | None, bool, str | None]:
    """Compute a dynamics-preserving linear gain filter targeting -14 LUFS."""
    lufs = float(stats["integrated_lufs"])
    tp = float(stats["true_peak_db"])

    def _loudnorm_fallback() -> tuple[str, bool, str]:
        if source is not None and ffmpeg:
            m = _measure_loudnorm_pass1(source, ffmpeg)
            if m is not None:
                flt = (
                    f"loudnorm=I=-14:TP=-1.2:LRA=11:"
                    f"measured_I={m['input_i']}:measured_TP={m['input_tp']}:"
                    f"measured_LRA={m['input_lra']}:measured_thresh={m['input_thresh']}:"
                    f"offset={m['target_offset']}:linear=true"
                )
                return flt, False, "norm(2pass)"
        return "loudnorm=I=-14:TP=-1.2:LRA=11", False, "norm(1pass)"

    if lufs <= -60.0 or tp <= -90.0:
        return _loudnorm_fallback()

    plr_db = tp - lufs
    needed_gain = max(-12.0, min(12.0, -14.0 - lufs))
    projected_tp = tp + needed_gain
    if abs(needed_gain) < 0.3:
        return None, False, None
    if projected_tp <= -1.0:
        return f"volume={needed_gain:+.2f}dB", False, f"lin_norm({needed_gain:+.1f}dB)"
    if plr_db >= 14.0:
        safe_gain = max(-12.0, min(needed_gain, -1.2 - tp))
        if abs(safe_gain) < 0.3:
            return None, False, "PLR-keep"
        return f"volume={safe_gain:+.2f}dB", False, f"lin_norm({safe_gain:+.1f}dB,PLR-safe)"
    if projected_tp <= 2.5:
        return f"volume={needed_gain:+.2f}dB", True, f"lin_norm({needed_gain:+.1f}dB+lim)"
    return _loudnorm_fallback()


def _select_sr_xover_hz(
    stats: dict[str, Any] | None,
    source: Path | None = None,
    duration_sec: float = 0.0,
) -> int:
    """Select adaptive crossover frequency from exact MP3 rolloff knee (14200..18500 Hz)."""
    if stats is not None:
        xo = int(stats.get("sr_xover_hz", 0) or 0)
        if xo > 0:
            return xo
        return 18000 if int(stats.get("hf_cutoff_hz", 0) or 0) >= 19000 else 15000
    if source is not None:
        try:
            _, _, _, _, b14_db, b17_db, b20_db, xo = _estimate_noise_profile(source, duration_sec, 2)
            if xo > 0:
                return xo
            if (b14_db - b17_db) < 18.0 and (b17_db - b20_db) >= 18.0:
                return 18000
        except Exception:
            pass
    return 15000


def _build_sr_lo_chain(xover_hz: int = 15000) -> str:
    """Wide (±1000 Hz) complementary constant-power linear-phase lowpass time-aligned with SR hi-band."""
    return (
        f"firequalizer=gain_entry='entry(0,0);entry({xover_hz - 1000},0);entry({xover_hz - 500},-0.8);"
        f"entry({xover_hz},-3.0);entry({xover_hz + 500},-10.0);entry({xover_hz + 1000},-90)':delay=0.02"
    )


def _compute_sr_match_and_slope(
    source: Path,
    sr_wav: Path,
    duration_sec: float = 0.0,
    target_drop_db: float | None = None,
    xover_hz: int = 15000,
    bright_extra_db: float = 0.0,
) -> tuple[float, float]:
    """Measure unbiased full-signal Welch PSD crossover match (dB) and natural HF slope (dB/kHz)."""
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        return 0.0, 1.8
    try:
        import numpy as np

        ss = max(0.0, (duration_sec * 0.35) if duration_sec > 60.0 else 0.0)
        dur = min(60.0, duration_sec) if duration_sec > 0.0 else 60.0

        def _read_48k_mono(path: Path) -> Any:
            cmd = [ffmpeg, "-hide_banner", "-nostdin", "-v", "error"]
            if ss > 0.0:
                cmd += ["-ss", f"{ss:.2f}"]
            cmd += ["-t", f"{dur:.2f}", "-i", str(path), "-map", "0:a:0", "-vn", "-ar", "48000", "-ac", "1", "-f", "f32le", "pipe:1"]
            raw = subprocess.run(cmd, capture_output=True, creationflags=_SUBPROCESS_FLAGS).stdout
            return np.frombuffer(raw, dtype=np.float32)

        with ThreadPoolExecutor(max_workers=2) as rd_ex:
            f_src = rd_ex.submit(_read_48k_mono, source)
            f_nv = rd_ex.submit(_read_48k_mono, sr_wav)
            a_src = f_src.result()
            a_nv = f_nv.result()
        n = min(len(a_src), len(a_nv))
        if n < 8192:
            return 0.0, 1.8
        a_src = a_src[:n]
        a_nv = a_nv[:n]
        hop = 8192
        n_frames = n // hop
        if n_frames < 2:
            return 0.0, 1.8
        win = np.hanning(hop).astype(np.float32)
        freqs = np.fft.rfftfreq(hop, 1.0 / 48000.0)
        spec_src = np.abs(np.fft.rfft(a_src[: n_frames * hop].reshape(n_frames, hop) * win, axis=1)) ** 2
        spec_nv = np.abs(np.fft.rfft(a_nv[: n_frames * hop].reshape(n_frames, hop) * win, axis=1)) ** 2
        psd_src = np.mean(spec_src, axis=0)
        psd_nv = np.mean(spec_nv, axis=0)
        pk_src = np.percentile(spec_src, 95, axis=0)
        pk_nv = np.percentile(spec_nv, 95, axis=0)

        m_lo = (freqs >= float(xover_hz - 2500)) & (freqs <= float(xover_hz - 1500))
        m_src = (freqs >= float(xover_hz - 1000)) & (freqs <= float(xover_hz - 100))
        if xover_hz < 17000:
            # Skip 16000 Hz and 16807 Hz carrier bins when measuring NovaSR musical level
            m_nv = (
                (freqs >= float(xover_hz + 500))
                & (freqs <= float(xover_hz + 1500))
                & ~((freqs >= 15900.0) & (freqs <= 16100.0))
                & ~((freqs >= 16700.0) & (freqs <= 16900.0))
            )
        else:
            m_nv = (freqs >= float(xover_hz + 500)) & (freqs <= float(xover_hz + 1500))
        if not np.any(m_lo) or not np.any(m_src) or not np.any(m_nv):
            return 0.0, 1.8
        lo_db = 10.0 * math.log10(max(float(np.mean(psd_src[m_lo])), 1e-18))
        src_db = 10.0 * math.log10(max(float(np.mean(psd_src[m_src])), 1e-18))
        nv_db = 10.0 * math.log10(max(float(np.mean(psd_nv[m_nv])), 1e-18))
        pk_src_db = 10.0 * math.log10(max(float(np.mean(pk_src[m_src])), 1e-18))
        pk_nv_db = 10.0 * math.log10(max(float(np.mean(pk_nv[m_nv])), 1e-18))
        if src_db < -95.0 or nv_db < -95.0:
            return 0.0, 1.8
        slope_db_per_khz = max(0.8, min(3.5, (lo_db - src_db) / 1.45))
        drop_db = (target_drop_db if target_drop_db is not None else slope_db_per_khz * 1.55) + bright_extra_db
        gain_mean = (src_db - drop_db) - nv_db
        gain_pk = (pk_src_db - drop_db) - pk_nv_db
        gain_db = max(-6.0, min(20.0, min(gain_mean, gain_pk)))
        return gain_db, round(slope_db_per_khz, 2)
    except Exception:
        return 0.0, 1.8


def _compute_novasr_match_db(
    source: Path,
    sr_wav: Path,
    duration_sec: float = 0.0,
    target_drop_db: float = 2.0,
    xover_hz: int = 15000,
) -> float:
    """Return active-frame crossover level match (dB)."""
    gain_db, _ = _compute_sr_match_and_slope(
        source, sr_wav, duration_sec=duration_sec, target_drop_db=target_drop_db, xover_hz=xover_hz
    )
    return gain_db


def _build_novasr_hi_chain(nv_gain_db: float, xover_hz: int = 15000) -> str:
    """Exact-depth 16 kHz carrier-trimmed 64-bit EQ + wide constant-power FIR chain for NovaSR."""
    notch = "equalizer=f=16000:t=q:w=800:g=-30:r=f64," if xover_hz < 17000 else ""
    curve = (
        f"entry(0,-90);entry({xover_hz - 1000},-90);entry({xover_hz - 500},-10.0);"
        f"entry({xover_hz},-3.0);entry({xover_hz + 500},-0.8);entry({xover_hz + 1000},0);"
        "entry(21500,-1.5);entry(23000,-6.0);entry(23900,-12.0)"
    )
    return (
        f"{notch}"
        f"firequalizer=gain_entry='{curve}':delay=0.02,"
        f"volume={nv_gain_db:+.2f}dB"
    )


def _build_apbwe_hi_chain(gain_db: float, xover_hz: int = 15000, slope_db_per_khz: float = 1.8) -> str:
    """Wide (±1000 Hz) constant-power crossover + gentle natural slope continuation for AP-BWE."""
    edge_hz = xover_hz + 1000
    slope = min(float(slope_db_per_khz), 2.8)
    pts = [
        "entry(0,-90)",
        f"entry({xover_hz - 1000},-90)",
        f"entry({xover_hz - 500},-10.0)",
        f"entry({xover_hz},-3.0)",
        f"entry({xover_hz + 500},-0.8)",
        f"entry({edge_hz},0)",
    ]
    g225 = -slope * max(0.0, (22500 - edge_hz) / 1000.0)
    pts.extend([
        f"entry(22500,{g225:.1f})",
        f"entry(23800,{g225 - 4.0:.1f})",
    ])
    return f"firequalizer=gain_entry='{';'.join(pts)}':delay=0.02,volume={gain_db:+.2f}dB"


def _build_parallel_ir_stage(
    in_lbl: str,
    ir_idx: int,
    hp_hz: int,
    lp_hz: int,
    wet: float,
    out_lbl: str,
) -> str:
    """Apply Abbey-Road band-limited parallel convolution reverb preserving 0 dB dry signal."""
    return (
        f"[{in_lbl}]asplit=2[{out_lbl}_dry][{out_lbl}_snd];"
        f"[{out_lbl}_snd]highpass=f={hp_hz}:poles=2,lowpass=f={lp_hz}:poles=2[{out_lbl}_f];"
        f"[{out_lbl}_f][{ir_idx}:a:0]afir=dry=1:wet=1:gtype=none:irnorm=-1,volume={wet:.4f}[{out_lbl}_rev];"
        f"[{out_lbl}_dry][{out_lbl}_rev]amix=inputs=2:normalize=0:duration=first[{out_lbl}]"
    )


def _build_musical_bus_filters(musical_cfg: dict[str, Any], makeup_db: float = 0.0) -> list[str]:
    """Build gentle analog warmth EQ, low-mid cleanup, glue compression, de-harsh, soft-clip, and optional makeup gain."""
    bus: list[str] = []
    warmth = float(musical_cfg.get("warmth_db", 0.0))
    if warmth > 0.0:
        bus.append(f"equalizer=f=180:t=q:w=1.0:g={warmth:.2f}")
    if musical_cfg.get("use_lowmid_clean"):
        bus.append("equalizer=f=310:t=q:w=1.6:g=-0.8")
    if musical_cfg.get("use_glue"):
        bus.append("acompressor=threshold=0.22:ratio=1.4:attack=28:release=140:knee=4:makeup=1.04")
    if musical_cfg.get("use_deharsh"):
        bus.extend([
            "equalizer=f=3200:t=q:w=1.8:g=-0.9",
            "deesser=i=0.18:m=0.3:f=0.5:s=o",
        ])
    if musical_cfg.get("use_softclip", True):
        bus.append("asoftclip=type=tanh:threshold=0.88")
    if makeup_db > 0.0:
        bus.append(f"volume=+{makeup_db:.2f}dB")
    return bus


def get_ai_runtime_summary() -> str:
    """Return a compact hardware & AI model readiness summary for GUI display."""
    models_dir = Path(__file__).with_name("models")
    ready_count = sum([
        (models_dir / "Kim_Vocal_2.onnx").is_file(),
        (models_dir / "UVR-MDX-NET-Voc_FT.onnx").is_file(),
        (models_dir / "Reverb_HQ_By_FoxJoy.onnx").is_file(),
        (models_dir / "htdemucs_fp16weights.onnx").is_file(),
        (models_dir / "roformer" / "duality_student_core_t1100.onnx").is_file()
        and (models_dir / "roformer" / "duality_student_core_t1100.onnx.data").is_file(),
        (models_dir / "df3" / "enc.onnx").is_file(),
        (models_dir / "novasr.onnx").is_file(),
        (models_dir / "apbwe.onnx").is_file(),
        (models_dir / "apollo.onnx").is_file(),
        (models_dir / "flashsr.onnx").is_file(),
        (models_dir / "gtcrn.onnx").is_file(),
    ])
    threads = max(4, (os.cpu_count() or 4) - 2)
    try:
        import onnxruntime as ort

        provs = ort.get_available_providers()
        accel = "DirectML GPU + CPU" if "DmlExecutionProvider" in provs else "CPU"
    except Exception:
        accel = "FFmpeg DSP"
    return f"AI Engine: {accel} ({threads} luồng tối ưu) | {ready_count}/11 mô hình ONNX sẵn sàng"


def upsample_to_flac(
    source: Path,
    output_dir: Path | None = None,
    sample_rate: int | None = 48000,
    overwrite: bool = False,
    clean: str = "off",
    normalize: bool = False,
    info_out: list[str] | None = None,
    output_format: str = "flac16",
    cancel_event: threading.Event | None = None,
    proc_registry: list[subprocess.Popen[str]] | None = None,
    proc_lock: threading.Lock | None = None,
    progress_cb: Callable[[float, str], None] | None = None,
    skip_existing: bool = False,
    export_stems: bool = False,
    ai_shifts: int = 1,
    reference: Path | None = None,
    package_rar: bool = False,
) -> Path | None:
    """Upsample, restore with AI/adaptive DSP, and/or normalize audio. Returns None if skipped."""
    if cancel_event and cancel_event.is_set():
        raise InterruptedError("Đã hủy")

    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise RuntimeError("Không tìm thấy FFmpeg. Hãy cài FFmpeg và thêm vào PATH.")
    source = source.expanduser().resolve()
    if not source.is_file():
        raise FileNotFoundError(source)
    if source.suffix.lower() not in SUPPORTED_EXTENSIONS:
        raise ValueError(f"Định dạng không hỗ trợ: {source.suffix}")
    if clean not in CLEAN_PRESETS:
        raise ValueError(f"clean chỉ nhận: {', '.join(CLEAN_PRESETS)}")
    if output_format not in OUTPUT_FORMATS:
        raise ValueError(f"output_format chỉ nhận: {', '.join(OUTPUT_FORMATS)}")

    target_rate = None if (sample_rate is None or sample_rate == 0) else sample_rate
    if target_rate is not None and not 8000 <= target_rate <= 384000:
        raise ValueError("Sample rate đích phải từ 8000 đến 384000 Hz (hoặc 0 để giữ nguyên)")

    if target_rate is not None:
        if output_format == "opus" and target_rate > 48000:
            target_rate = 48000
        elif output_format == "m4a" and target_rate > 96000:
            target_rate = 96000

    info = (
        inspect_audio(source)
        if shutil.which("ffprobe")
        else {"sample_rate": 0, "has_cover": False, "duration": 0.0, "channels": 2}
    )
    source_rate = int(info.get("sample_rate", 0) or 0)
    duration_sec = float(info.get("duration", 0.0) or 0.0)
    channels = int(info.get("channels", 2) or 2)
    ext = OUTPUT_FORMATS[output_format]["ext"]

    do_resample = target_rate is not None and (not source_rate or target_rate > source_rate)
    if not do_resample and clean == "off" and not normalize and source.suffix.lower() == f".{ext}":
        return None

    folder = output_dir.expanduser().resolve() if output_dir else source.parent
    folder.mkdir(parents=True, exist_ok=True)

    suffix_parts: list[str] = []
    if do_resample:
        suffix_parts.append(f"{target_rate}Hz")
    if clean != "off":
        suffix_parts.append(clean)
    if normalize:
        suffix_parts.append("norm")
    if not suffix_parts:
        suffix_parts.append(output_format)
    dest = folder / f"{source.stem}_{'_'.join(suffix_parts)}.{ext}"

    if dest.resolve() == source:
        raise ValueError("Tệp đầu ra trùng với tệp đầu vào")
    if dest.exists() and not overwrite:
        if skip_existing and dest.stat().st_size > 0:
            return None
        raise FileExistsError(f"Đã tồn tại: {dest} (dùng --overwrite để ghi đè hoặc --resume để bỏ qua)")

    temp_ctx: tempfile.TemporaryDirectory[str] | None = None
    sr_wav_path: Path | None = None
    stem_paths: tuple[Path, Path] | None = None
    stem_air_wav: Path | None = None
    stem_df3_used = False
    demucs_paths: dict[str, Path] | None = None

    try:
        filters: list[str] = []
        notes_list: list[str] = []
        stats: dict[str, Any] | None = None
        used_arnndn = False
        need_limiter = clean != "off"
        used_loudnorm = False
        use_mono_bass = False
        stereo_width = 1.12
        auto_neural_full = False
        auto_air_polish = False
        sr_use_fir_crossover = False
        sr_is_apbwe = False
        auto_musical_stem = False
        auto_musical_stream = False
        demucs_musical = False
        musical_cfg: dict[str, Any] | None = None
        vocal_ir_path: Path | None = None
        room_ir_path: Path | None = None

        if clean in {"auto", "normalize", "restore_pro", "musical_4stem"} or normalize:
            stats = analyze_signal(source, duration=duration_sec, channels=channels)

        shift_tag = "+2xShift" if ai_shifts >= 2 else ""

        if clean == "master_ai":
            import ai_df3
            import ai_sr
            import ai_stem

            if not ai_stem.is_available():
                raise RuntimeError(
                    "Thiếu onnxruntime hoặc models/Kim_Vocal_2.onnx để chạy AI Master Toàn Diện."
                )
            temp_ctx = tempfile.TemporaryDirectory(prefix="master_ai_")
            v_wav = Path(temp_ctx.name) / "vocal.wav"
            i_wav = Path(temp_ctx.name) / "inst.wav"
            use_voc_ft = ai_stem.is_voc_ft_available()
            use_drv = ai_stem.is_dereverb_available()
            use_df3_voc = ai_df3.is_available()
            use_nova = ai_sr.is_novasr_available()

            def _on_mai_prog(pct: float, sp: str) -> None:
                if progress_cb:
                    progress_cb(pct * 0.40, sp)

            v_out, i_out = ai_stem.separate_stems_ensemble(
                source,
                v_wav,
                i_wav,
                shifts=ai_shifts,
                cancel_event=cancel_event,
                progress_cb=_on_mai_prog,
            )
            v_stage = v_out
            if use_drv:
                v_dry = Path(temp_ctx.name) / "vocal_dry.wav"
                v_stage = ai_stem.run_dereverb(
                    v_stage,
                    v_dry,
                    shifts=1,
                    wet_mix=0.40,
                    cancel_event=cancel_event,
                    progress_cb=lambda p, sp: progress_cb(40.0 + p * 0.15, sp) if progress_cb else None,
                )
            ai_stem.release_mdx_session()
            if use_df3_voc:
                v_stage = ai_df3.run_df3(
                    v_stage,
                    Path(temp_ctx.name) / "vocal_df3.wav",
                    channels=2,
                    cancel_event=cancel_event,
                    progress_cb=lambda p, sp: progress_cb(55.0 + p * 0.15, sp) if progress_cb else None,
                    atten_lim_db=20.0,
                )
                stem_df3_used = True
            if use_nova:
                stem_air_wav = ai_sr.run_novasr(
                    source,
                    Path(temp_ctx.name) / "air_48k.wav",
                    channels=2,
                    cancel_event=cancel_event,
                    progress_cb=lambda p, sp: progress_cb(70.0 + p * 0.10, sp) if progress_cb else None,
                )

            stem_paths = (v_stage, i_out)
            use_mono_bass = channels == 2
            parts = ["Kim2"]
            if use_voc_ft:
                parts.append("VocFT")
            if use_drv:
                parts.append("DeReverb")
            if use_df3_voc:
                parts.append("DFNet3")
            if use_nova:
                parts.append("NovaSR23k")
            notes_list.append(f"MasterAI({'+'.join(parts)}{shift_tag})")
        elif clean == "stem_hq":
            import ai_df3
            import ai_stem

            if not ai_stem.is_available():
                raise RuntimeError(
                    "Thiếu onnxruntime hoặc models/Kim_Vocal_2.onnx để chạy tách AI Ensemble."
                )
            temp_ctx = tempfile.TemporaryDirectory(prefix="stem_hq_")
            v_wav = Path(temp_ctx.name) / "vocal.wav"
            i_wav = Path(temp_ctx.name) / "inst.wav"
            use_voc_ft = ai_stem.is_voc_ft_available()
            use_drv = ai_stem.is_dereverb_available()
            use_df3_voc = ai_df3.is_available()

            def _on_hq_prog(pct: float, sp: str) -> None:
                if progress_cb:
                    progress_cb(pct * (0.45 if (use_drv or use_df3_voc) else 0.75), sp)

            v_out, i_out = ai_stem.separate_stems_ensemble(
                source,
                v_wav,
                i_wav,
                shifts=ai_shifts,
                cancel_event=cancel_event,
                progress_cb=_on_hq_prog,
            )
            v_stage = v_out
            if use_drv:
                def _on_hq_drv(pct: float, sp: str) -> None:
                    if progress_cb:
                        progress_cb(45.0 + pct * (0.15 if use_df3_voc else 0.30), sp)

                v_dry = Path(temp_ctx.name) / "vocal_dry.wav"
                v_stage = ai_stem.run_dereverb(
                    v_stage,
                    v_dry,
                    shifts=1,
                    wet_mix=0.40,
                    cancel_event=cancel_event,
                    progress_cb=_on_hq_drv,
                )
            if use_df3_voc:
                def _on_hq_df3(pct: float, sp: str) -> None:
                    if progress_cb:
                        base = 60.0 if use_drv else 45.0
                        span = 15.0 if use_drv else 30.0
                        progress_cb(base + pct * (span / 100.0), sp)

                v_stage = ai_df3.run_df3(
                    v_stage,
                    Path(temp_ctx.name) / "vocal_df3.wav",
                    channels=2,
                    cancel_event=cancel_event,
                    progress_cb=_on_hq_df3,
                    atten_lim_db=20.0,
                )
                stem_df3_used = True

            stem_paths = (v_stage, i_out)
            parts = ["Kim2"]
            if use_voc_ft:
                parts.append("VocFT")
            if use_drv:
                parts.append("DeReverb")
            if use_df3_voc:
                parts.append("DFNet3")
            notes_list.append(f"EnsembleAI({'+'.join(parts)}{shift_tag})")
        elif clean == "stem_roformer":
            import ai_df3
            import ai_stem

            if not ai_stem.is_roformer_available():
                raise RuntimeError(
                    "Thiếu onnxruntime hoặc models/roformer/duality_student_core_t1100.onnx để chạy Mel-Band RoFormer."
                )
            temp_ctx = tempfile.TemporaryDirectory(prefix="roformer_")
            v_wav = Path(temp_ctx.name) / "vocal.wav"
            i_wav = Path(temp_ctx.name) / "inst.wav"
            use_df3_voc = ai_df3.is_available()

            def _on_ro_prog(pct: float, sp: str) -> None:
                if progress_cb:
                    progress_cb(pct * (0.60 if use_df3_voc else 0.75), sp)

            v_out, i_out = ai_stem.separate_stems_roformer(
                source,
                v_wav,
                i_wav,
                shifts=ai_shifts,
                cancel_event=cancel_event,
                progress_cb=_on_ro_prog,
            )
            v_stage = v_out
            if use_df3_voc:
                def _on_ro_df3(pct: float, sp: str) -> None:
                    if progress_cb:
                        progress_cb(60.0 + pct * 0.15, sp)

                v_stage = ai_df3.run_df3(
                    v_stage,
                    Path(temp_ctx.name) / "vocal_df3.wav",
                    channels=2,
                    cancel_event=cancel_event,
                    progress_cb=_on_ro_df3,
                    atten_lim_db=20.0,
                )
                stem_df3_used = True
                notes_list.append(f"RoFormer(Vocal+DFNet3{shift_tag})")
            else:
                notes_list.append(f"RoFormer(Vocal{shift_tag})")
            stem_paths = (v_stage, i_out)
        elif clean == "stem_pro":
            import ai_df3
            import ai_stem

            if not ai_stem.is_available():
                raise RuntimeError(
                    "Thiếu onnxruntime hoặc models/Kim_Vocal_2.onnx để chạy tách AI Vocal + Beat."
                )
            temp_ctx = tempfile.TemporaryDirectory(prefix="stem_pro_")
            v_wav = Path(temp_ctx.name) / "vocal.wav"
            i_wav = Path(temp_ctx.name) / "inst.wav"
            use_df3_voc = ai_df3.is_available()

            def _on_stem_prog(pct: float, sp: str) -> None:
                if progress_cb:
                    progress_cb(pct * (0.55 if use_df3_voc else 0.75), sp)

            v_out, i_out = ai_stem.separate_stems(
                source,
                v_wav,
                i_wav,
                shifts=ai_shifts,
                cancel_event=cancel_event,
                progress_cb=_on_stem_prog,
            )
            if use_df3_voc:
                def _on_voc_df3(pct: float, sp: str) -> None:
                    if progress_cb:
                        progress_cb(55.0 + pct * 0.25, sp)

                v_clean = ai_df3.run_df3(
                    v_out,
                    Path(temp_ctx.name) / "vocal_df3.wav",
                    channels=2,
                    cancel_event=cancel_event,
                    progress_cb=_on_voc_df3,
                    atten_lim_db=22.0,
                )
                stem_paths = (v_clean, i_out)
                stem_df3_used = True
                notes_list.append(f"StemAI(KimVocal2+DFNet3{shift_tag})")
            else:
                stem_paths = (v_out, i_out)
                notes_list.append(f"StemAI(KimVocal2{shift_tag})")
        elif clean == "stem_demucs":
            import ai_df3
            import ai_stem

            if not ai_stem.is_demucs_available():
                raise RuntimeError(
                    "Thiếu onnxruntime hoặc models/htdemucs_fp16weights.onnx để chạy tách 4 lớp Demucs v4."
                )
            temp_ctx = tempfile.TemporaryDirectory(prefix="demucs4_")
            use_df3_voc = ai_df3.is_available()

            def _on_dem_prog(pct: float, sp: str) -> None:
                if progress_cb:
                    progress_cb(pct * (0.55 if use_df3_voc else 0.75), sp)

            demucs_paths = ai_stem.separate_stems_demucs(
                source,
                Path(temp_ctx.name),
                shifts=ai_shifts,
                cancel_event=cancel_event,
                progress_cb=_on_dem_prog,
            )
            if use_df3_voc:
                def _on_dem_df3(pct: float, sp: str) -> None:
                    if progress_cb:
                        progress_cb(55.0 + pct * 0.20, sp)

                demucs_paths["vocals"] = ai_df3.run_df3(
                    demucs_paths["vocals"],
                    Path(temp_ctx.name) / "vocals_df3.wav",
                    channels=2,
                    cancel_event=cancel_event,
                    progress_cb=_on_dem_df3,
                    atten_lim_db=22.0,
                )
                stem_df3_used = True
                notes_list.append(f"Demucs4(V+DFNet3/D/B/O{shift_tag})")
            else:
                notes_list.append(f"Demucs4(V/D/B/O{shift_tag})")
        elif clean == "musical_4stem":
            import ai_musical
            import ai_sr
            import ai_stem

            if not ai_stem.is_demucs_available():
                raise RuntimeError(
                    "Thiếu onnxruntime hoặc models/htdemucs_fp16weights.onnx để chạy AI Master 4 lớp Demucs v4."
                )
            temp_ctx = tempfile.TemporaryDirectory(prefix="mus4_")

            def _on_m4_dem(pct: float, sp: str) -> None:
                if progress_cb:
                    progress_cb(pct * 0.50, sp)

            demucs_paths = ai_stem.separate_stems_demucs(
                source,
                Path(temp_ctx.name),
                shifts=ai_shifts,
                cancel_event=cancel_event,
                progress_cb=_on_m4_dem,
            )
            hf_cut = bool((stats or {}).get("hf_cutoff")) and not (
                source_rate >= 88200 and float((stats or {}).get("hf_cliff_db", 0.0)) < 24.0
            )
            sr_tag = ""
            if 0 < source_rate <= 22050 or hf_cut:
                if duration_sec <= 900.0 and ai_sr.is_apbwe_available():
                    stem_air_wav = ai_sr.run_apbwe(
                        source,
                        Path(temp_ctx.name) / "apbwe_48k.wav",
                        channels=channels,
                        cancel_event=cancel_event,
                        progress_cb=lambda p, sp: progress_cb(50.0 + p * 0.25, sp) if progress_cb else None,
                    )
                    sr_is_apbwe = True
                    sr_tag = "+APBWE"
                elif ai_sr.is_novasr_available():
                    stem_air_wav = ai_sr.run_novasr(
                        source,
                        Path(temp_ctx.name) / "nova_48k.wav",
                        channels=channels,
                        cancel_event=cancel_event,
                        progress_cb=lambda p, sp: progress_cb(50.0 + p * 0.25, sp) if progress_cb else None,
                    )
                    sr_tag = "+NovaSR"
            musical_cfg = ai_musical.compute_musical_profile(
                stats or {},
                channels=channels,
                duration_sec=duration_sec,
                has_stem_ai=False,
            )
            if not musical_cfg.get("enabled"):
                musical_cfg = {
                    "enabled": True,
                    "use_stems": False,
                    "vocal_wet": 0.09,
                    "inst_wet": 0.05,
                    "full_wet": 0.045,
                    "stereo_slev": 1.10,
                    "warmth_db": 0.7,
                    "use_glue": False,
                    "use_deharsh": False,
                    "use_clarity": True,
                }
            vocal_ir_path = ai_musical.generate_vocal_plate_ir(Path(temp_ctx.name) / "vocal_plate_ir.wav")
            room_ir_path = ai_musical.generate_room_ambience_ir(Path(temp_ctx.name) / "room_amb_ir.wav")
            demucs_musical = True
            notes_list.append(f"Musical4Stem(Demucs4+Plate/RoomIR{sr_tag}{shift_tag})")
        elif clean == "dereverb":
            import ai_stem

            if not ai_stem.is_dereverb_available():
                raise RuntimeError(
                    "Thiếu onnxruntime hoặc models/Reverb_HQ_By_FoxJoy.onnx để chạy khử vang AI."
                )
            temp_ctx = tempfile.TemporaryDirectory(prefix="dereverb_")
            sr_wav_path = Path(temp_ctx.name) / "dry_44k.wav"

            def _on_drv_prog(pct: float, sp: str) -> None:
                if progress_cb:
                    progress_cb(pct * 0.75, sp)

            ai_stem.run_dereverb(
                source,
                sr_wav_path,
                shifts=ai_shifts,
                cancel_event=cancel_event,
                progress_cb=_on_drv_prog,
            )
            auto_neural_full = True
            notes_list.append(f"DeReverbAI(FoxJoy{shift_tag})")
        elif clean == "restore_pro":
            import ai_df3
            import ai_sr
            import ai_stem

            temp_ctx = tempfile.TemporaryDirectory(prefix="restore_pro_")
            sr_wav_path = Path(temp_ctx.name) / "sr_48k.wav"
            use_drv = ai_stem.is_dereverb_available()

            def _on_ai_prog(pct: float, sp: str) -> None:
                if progress_cb:
                    if use_drv:
                        progress_cb(40.0 + pct * 0.35, sp)
                    else:
                        progress_cb(pct * 0.75, sp)

            if ai_df3.is_available():
                df_src = source
                if use_drv:
                    drv_wav = Path(temp_ctx.name) / "derev_44k.wav"
                    ai_stem.run_dereverb(
                        source,
                        drv_wav,
                        shifts=ai_shifts,
                        cancel_event=cancel_event,
                        progress_cb=lambda p, sp: progress_cb(p * 0.40, sp) if progress_cb else None,
                    )
                    df_src = drv_wav
                ai_stem.release_mdx_session()
                ai_df3.run_df3(
                    df_src,
                    sr_wav_path,
                    channels=channels,
                    cancel_event=cancel_event,
                    progress_cb=_on_ai_prog,
                    atten_lim_db=26.0,
                )
                need_nova = ai_sr.is_novasr_available() and (
                    source_rate <= 24000 or bool((stats or {}).get("hf_cutoff"))
                )
                if need_nova:
                    nova_wav = Path(temp_ctx.name) / "restore_nova_48k.wav"
                    ai_sr.run_novasr(
                        sr_wav_path,
                        nova_wav,
                        channels=channels,
                        cancel_event=cancel_event,
                        progress_cb=lambda p, sp: progress_cb(75.0 + p * 0.10, sp) if progress_cb else None,
                    )
                    stem_air_wav = nova_wav
                    sr_use_fir_crossover = True
                auto_neural_full = not need_nova
                notes_list.append(
                    f"RestorePro(DeReverbAI{shift_tag}+DFNet3-48k{'+NovaSR23k' if need_nova else ''}+MonoBass)"
                    if use_drv
                    else f"RestorePro(DeepFilterNet3-48k{'+NovaSR23k' if need_nova else ''}+Dereverb+MonoBass)"
                )
            else:
                if not ai_sr.is_available():
                    raise RuntimeError(
                        "Thiếu model DeepFilterNet3 (models/df3/) hoặc models/flashsr.onnx để chạy Phục chế toàn diện."
                    )
                ai_sr.run_neural_restore(
                    source,
                    sr_wav_path,
                    channels=channels,
                    use_gtcrn=True,
                    use_flashsr=True,
                    cancel_event=cancel_event,
                    progress_cb=_on_ai_prog,
                )
                auto_neural_full = source_rate <= 24000
                notes_list.append(
                    f"RestorePro({'GTCRN+' if ai_sr.is_gtcrn_available() else ''}FlashSR+Dereverb+MonoBass)"
                )

            filters.extend([
                "silenceremove=start_periods=1:start_silence=0.15:start_threshold=-55dB:detection=peak",
                "compand=attacks=0.01:decays=0.25:points=-80/-95|-42/-52|-28/-28|0/0",
                "equalizer=f=280:t=q:w=1.4:g=-1.5",
                "equalizer=f=3800:t=q:w=2.0:g=-1.5",
                "treble=g=1.5:f=12000:t=q:w=0.7",
            ])
            use_mono_bass = channels == 2
        elif clean == "ai_novasr":
            import ai_sr

            if not ai_sr.is_novasr_available():
                raise RuntimeError(
                    "Thiếu onnxruntime hoặc models/novasr.onnx để chạy Tái tạo AI Siêu tốc (NovaSR)."
                )
            temp_ctx = tempfile.TemporaryDirectory(prefix="novasr_")
            sr_wav_path = Path(temp_ctx.name) / "sr_48k.wav"

            def _on_ai_prog(pct: float, sp: str) -> None:
                if progress_cb:
                    progress_cb(pct * 0.75, sp)

            ai_sr.run_novasr(
                source,
                sr_wav_path,
                channels=channels,
                cancel_event=cancel_event,
                progress_cb=_on_ai_prog,
            )
            auto_neural_full = source_rate <= 24000
            sr_use_fir_crossover = source_rate > 24000
            notes_list.append("NovaSR(AI 15k+)" if source_rate > 24000 else "NovaSR(AI full)")
        elif clean == "ai_apbwe":
            import ai_sr

            if not ai_sr.is_apbwe_available():
                raise RuntimeError(
                    "Thiếu onnxruntime hoặc models/apbwe.onnx để chạy Tái tạo Chi tiết (AP-BWE)."
                )
            temp_ctx = tempfile.TemporaryDirectory(prefix="apbwe_")
            sr_wav_path = Path(temp_ctx.name) / "apbwe_48k.wav"

            def _on_ai_prog(pct: float, sp: str) -> None:
                if progress_cb:
                    progress_cb(pct * 0.75, sp)

            ai_sr.run_apbwe(
                source,
                sr_wav_path,
                channels=channels,
                cancel_event=cancel_event,
                progress_cb=_on_ai_prog,
            )
            sr_is_apbwe = True
            auto_neural_full = source_rate <= 24000
            sr_use_fir_crossover = source_rate > 24000
            notes_list.append("APBWE(AI 15k+)" if source_rate > 24000 else "APBWE(AI full)")
        elif clean == "ai_apollo":
            import ai_apollo

            if not ai_apollo.is_available():
                raise RuntimeError(
                    "Thiếu onnxruntime hoặc models/apollo.onnx để chạy Phục hồi Nhạc Nén AI (Apollo)."
                )
            temp_ctx = tempfile.TemporaryDirectory(prefix="apollo_")
            sr_wav_path = Path(temp_ctx.name) / "apollo_44k.wav"

            def _on_ai_prog(pct: float, sp: str) -> None:
                if progress_cb:
                    progress_cb(pct * 0.75, sp)

            ai_apollo.run_apollo(
                source,
                sr_wav_path,
                channels=channels,
                cancel_event=cancel_event,
                progress_cb=_on_ai_prog,
            )
            auto_neural_full = True
            if normalize:
                stats = analyze_signal(sr_wav_path)
            notes_list.append("Apollo(Universal AI)")
        elif clean == "ai_sr":
            import ai_sr

            if not ai_sr.is_available():
                raise RuntimeError(
                    "Thiếu onnxruntime hoặc models/flashsr.onnx để chạy Tái tạo AI (FlashSR)."
                )
            temp_ctx = tempfile.TemporaryDirectory(prefix="flashsr_")
            sr_wav_path = Path(temp_ctx.name) / "sr_48k.wav"

            def _on_ai_prog(pct: float, sp: str) -> None:
                if progress_cb:
                    progress_cb(pct * 0.75, sp)

            ai_sr.run_flashsr(
                source,
                sr_wav_path,
                channels=channels,
                cancel_event=cancel_event,
                progress_cb=_on_ai_prog,
            )
            notes_list.append("FlashSR(AI 13k+)" if source_rate > 24000 else "FlashSR(AI full)")
            auto_neural_full = source_rate <= 24000

        if clean == "auto" and stats is not None:
            hf_cutoff = bool(stats.get("hf_cutoff")) and not (
                source_rate >= 88200 and float(stats.get("hf_cliff_db", 0.0)) < 24.0
            )
            auto_neural_used = False

            import ai_musical
            import ai_sr
            import ai_stem

            musical_cfg = ai_musical.compute_musical_profile(
                stats,
                channels=channels,
                duration_sec=duration_sec,
                has_stem_ai=ai_stem.is_available(),
            )
            want_stem_musical = bool(musical_cfg.get("enabled") and musical_cfg.get("use_stems"))
            need_apbwe_auto = (
                not stats.get("is_noisy_speech")
                and (0 < source_rate <= 22050 or hf_cutoff)
                and duration_sec <= 900.0
                and ai_sr.is_apbwe_available()
            )
            apbwe_gpu_ready: threading.Event | None = None
            apbwe_ex: ThreadPoolExecutor | None = None
            apbwe_fut: Any = None

            def _on_auto_ai(pct: float, sp: str) -> None:
                if progress_cb:
                    if want_stem_musical:
                        progress_cb(45.0 + pct * 0.30, sp)
                    else:
                        progress_cb(pct * 0.75, sp)

            if want_stem_musical:
                if temp_ctx is None:
                    temp_ctx = tempfile.TemporaryDirectory(prefix="automus_")
                v_wav = Path(temp_ctx.name) / "vocal.wav"
                i_wav = Path(temp_ctx.name) / "inst.wav"

                def _on_auto_stem(pct: float, sp: str) -> None:
                    if progress_cb:
                        progress_cb(pct * 0.45, sp)

                if need_apbwe_auto:
                    sr_wav_path = Path(temp_ctx.name) / "apbwe_48k.wav"
                    apbwe_gpu_ready = threading.Event()
                    apbwe_ex = ThreadPoolExecutor(max_workers=1)

                    def _on_apbwe_bg(pct: float, sp: str) -> None:
                        if apbwe_gpu_ready is not None and apbwe_gpu_ready.is_set():
                            _on_auto_ai(pct, sp)

                    apbwe_fut = apbwe_ex.submit(
                        ai_sr.run_apbwe,
                        source,
                        sr_wav_path,
                        channels=channels,
                        cancel_event=cancel_event,
                        progress_cb=_on_apbwe_bg,
                        gpu_ready_event=apbwe_gpu_ready,
                    )

                try:
                    v_out, i_out = ai_stem.separate_stems(
                        source,
                        v_wav,
                        i_wav,
                        shifts=ai_shifts,
                        cancel_event=cancel_event,
                        progress_cb=_on_auto_stem,
                    )
                except Exception:
                    if apbwe_gpu_ready is not None:
                        apbwe_gpu_ready.set()
                    if apbwe_fut is not None:
                        try:
                            apbwe_fut.result()
                        except Exception:
                            pass
                    if apbwe_ex is not None:
                        apbwe_ex.shutdown(wait=True)
                        apbwe_ex = None
                    raise
                finally:
                    if apbwe_gpu_ready is not None:
                        apbwe_gpu_ready.set()
                stem_paths = (v_out, i_out)
                auto_musical_stem = True

            if stats.get("is_noisy_speech") and duration_sec <= 600.0:
                import ai_df3

                if ai_df3.is_available():
                    if temp_ctx is None:
                        temp_ctx = tempfile.TemporaryDirectory(prefix="autodf3_")
                    sr_wav_path = Path(temp_ctx.name) / "df3_48k.wav"
                    ai_df3.run_df3(
                        source,
                        sr_wav_path,
                        channels=channels,
                        cancel_event=cancel_event,
                        progress_cb=_on_auto_ai,
                    )
                    auto_neural_full = True
                    auto_neural_used = True
                    notes_list.append("DFNet3(auto-speech)")

            if not auto_neural_used:
                if need_apbwe_auto:
                    if apbwe_fut is not None:
                        try:
                            apbwe_fut.result()
                        finally:
                            if apbwe_ex is not None:
                                apbwe_ex.shutdown(wait=True)
                                apbwe_ex = None
                    else:
                        if temp_ctx is None:
                            temp_ctx = tempfile.TemporaryDirectory(prefix="autoapbwe_")
                        sr_wav_path = Path(temp_ctx.name) / "apbwe_48k.wav"
                        ai_sr.run_apbwe(
                            source,
                            sr_wav_path,
                            channels=channels,
                            cancel_event=cancel_event,
                            progress_cb=_on_auto_ai,
                        )
                    sr_is_apbwe = True
                    auto_neural_full = source_rate <= 24000
                    auto_neural_used = auto_neural_full
                    sr_use_fir_crossover = not auto_neural_full
                    notes_list.append("APBWE(low-rate)" if auto_neural_full else "APBWE(auto 15k+)")
                elif (0 < source_rate <= 22050 or hf_cutoff) and duration_sec <= 7200.0 and ai_sr.is_novasr_available():
                    if temp_ctx is None:
                        temp_ctx = tempfile.TemporaryDirectory(prefix="autonova_")
                    sr_wav_path = Path(temp_ctx.name) / "nova_48k.wav"
                    ai_sr.run_novasr(
                        source,
                        sr_wav_path,
                        channels=channels,
                        cancel_event=cancel_event,
                        progress_cb=_on_auto_ai,
                    )
                    auto_neural_full = source_rate <= 24000
                    auto_neural_used = auto_neural_full
                    sr_use_fir_crossover = not auto_neural_full
                    notes_list.append("NovaSR(low-rate)" if auto_neural_full else "NovaSR(auto 15k+)")
                else:
                    auto_use_sr = (0 < source_rate <= 22050 and duration_sec <= 600.0) or (
                        hf_cutoff and duration_sec <= 600.0
                    )
                    if auto_use_sr and ai_sr.is_available():
                        if temp_ctx is None:
                            temp_ctx = tempfile.TemporaryDirectory(prefix="autonr_")
                        sr_wav_path = Path(temp_ctx.name) / "sr_48k.wav"
                        ai_sr.run_neural_restore(
                            source,
                            sr_wav_path,
                            channels=channels,
                            use_gtcrn=False,
                            use_flashsr=True,
                            cancel_event=cancel_event,
                            progress_cb=_on_auto_ai,
                        )
                        auto_neural_full = source_rate <= 24000
                        auto_neural_used = auto_neural_full
                        notes_list.append("FlashSR(low-rate)" if auto_neural_full else "FlashSR(auto 13k+)")
                    elif hf_cutoff:
                        auto_air_polish = True
                        notes_list.append("AirExt(15-21.5k)")

            if musical_cfg.get("enabled"):
                if temp_ctx is None:
                    temp_ctx = tempfile.TemporaryDirectory(prefix="automus_")
                if auto_musical_stem:
                    if sr_wav_path is not None and not auto_neural_full:
                        stem_air_wav = sr_wav_path
                        sr_wav_path = None
                    elif sr_wav_path is not None and auto_neural_full:
                        # Low-rate full-band SR: let streaming SR path handle it with room IR
                        stem_paths = None
                        auto_musical_stem = False
                if auto_musical_stem:
                    vocal_ir_path = ai_musical.generate_vocal_plate_ir(Path(temp_ctx.name) / "vocal_plate_ir.wav")
                    room_ir_path = ai_musical.generate_room_ambience_ir(Path(temp_ctx.name) / "room_amb_ir.wav")
                    notes_list.append(
                        f"MusicalAI(Stem+PlateIR {int(musical_cfg['vocal_wet'] * 100)}%+Warmth)"
                    )
                else:
                    ir_rate = 48000 if sr_wav_path is not None else (source_rate or 48000)
                    room_ir_path = ai_musical.generate_room_ambience_ir(
                        Path(temp_ctx.name) / "room_amb_ir.wav",
                        sample_rate=ir_rate,
                    )
                    auto_musical_stream = True
                    notes_list.append(
                        f"Musical(RoomIR {int(musical_cfg['full_wet'] * 100)}%+Warmth)"
                    )

            auto_pre, auto_note = build_auto_filters(
                stats, normalize=normalize, channels=channels, skip_denoise=auto_neural_used
            )
            filters.extend(auto_pre)
            notes_list.append(auto_note)
            if channels == 2 and float(stats.get("phase_corr", 1.0)) < 0.35 and not stats.get("phase_inverted"):
                use_mono_bass = True
                stereo_width = min(1.0, float(musical_cfg.get("stereo_slev", 1.0))) if (musical_cfg and musical_cfg.get("enabled")) else 1.0
                notes_list.append("MonoBass(<100Hz)")
            elif musical_cfg and musical_cfg.get("enabled") and float(musical_cfg.get("stereo_slev", 1.0)) > 1.0:
                stereo_width = float(musical_cfg["stereo_slev"])
        elif clean == "deep":
            filters.extend(["highpass=f=35:poles=2", "adeclick", "afftdn=nr=28:nf=-20:tn=1"])
            ai_flt = build_ai_denoise_filter(mix=1.0)
            if ai_flt:
                filters.append(ai_flt)
                used_arnndn = True
                notes_list.append("Deep(FFT28+RNNoise1.0+FFT14)")
            else:
                notes_list.append("Deep(FFT28+FFT14)")
            filters.extend([
                "afftdn=nr=14:nf=-30:tn=1",
                "compand=attacks=0.015:decays=0.22:points=-80/-100|-44/-58|-32/-32|0/0",
            ])
        elif clean == "ai":
            filters.extend(["highpass=f=25:poles=2", "afftdn=nr=16:nf=-26:tn=1"])
            ai_flt = build_ai_denoise_filter(mix=0.95)
            if ai_flt:
                filters.append(ai_flt)
                used_arnndn = True
                notes_list.append("FFT16+RNNoise(0.95)")
            else:
                filters.append("afftdn=nr=22:nf=-22:tn=1")
        elif clean == "hiss":
            filters.extend([
                "highpass=f=35:poles=2",
                "equalizer=f=220:t=q:w=1.2:g=-2.5",
                "bandreject=f=50:width_type=q:w=25",
                "bandreject=f=60:width_type=q:w=25",
                "adeclick",
                "afftdn=nr=28:nf=-22:tn=1",
                "compand=attacks=0.015:decays=0.22:points=-80/-100|-45/-58|-33/-33|0/0",
                "afftdn=nr=10:nf=-34:tn=1",
                "deesser=i=0.45:m=0.4:f=0.5:s=o",
                "treble=g=-2.5:f=10000:t=q:w=0.7",
                "lowpass=f=16500:poles=2",
            ])
            notes_list.append("DeHiss(Clear+FFT28+Gate+FFT10+LP16.5k)")
        elif clean == "voice":
            filters.extend(["highpass=f=80:poles=2", "adeclick", "afftdn=nr=20:nf=-24:tn=1"])
            ai_flt = build_ai_denoise_filter(mix=0.95)
            if ai_flt:
                filters.append(ai_flt)
                used_arnndn = True
                notes_list.append("FFT20+RNNoise(0.95)")
            filters.extend(["deesser=i=0.4:m=0.5:f=0.5:s=o", "speechnorm=e=6.25:r=0.0001:l=1"])
        elif clean == "dj":
            filters.append(CLEAN_PRESETS["dj"])
            use_mono_bass = channels == 2
            notes_list.append("DJ(EQ+MonoBass120Hz)" if use_mono_bass else "DJ(EQ)")
        elif clean == "master":
            filters.append(CLEAN_PRESETS["master"])
            use_mono_bass = channels == 2
            notes_list.append("Studio(3Band+MonoBass)" if use_mono_bass else "Studio(3Band)")
        elif clean not in {"off", "ai_novasr", "ai_apbwe", "ai_apollo", "ai_sr", "restore_pro", "master_ai", "stem_hq", "stem_roformer", "stem_pro", "stem_demucs", "musical_4stem", "dereverb"}:
            filters.append(CLEAN_PRESETS[clean])

        if cancel_event and cancel_event.is_set():
            raise InterruptedError("Đã hủy")

        if reference is not None:
            import ai_matchref

            ref_match = ai_matchref.compute_reference_match(source, reference, duration_sec=duration_sec)
            filters.append(ref_match["fir_filter"])
            ref_slev = float(ref_match.get("slev", 1.0))
            if channels == 2 and abs(ref_slev - 1.0) >= 0.03:
                filters.append(f"stereotools=mlev=1:slev={ref_slev:.3f}")
            ref_gain = float(ref_match.get("gain_db", 0.0))
            if not normalize and abs(ref_gain) >= 0.3:
                filters.append(f"volume={ref_gain:+.2f}dB")
                need_limiter = True
            notes_list.append(ref_match["note"])

        if normalize and stats is not None:
            norm_flt, norm_lim, norm_note = _build_linear_normalize_filter(stats, source=source, ffmpeg=ffmpeg)
            if norm_flt:
                filters.append(norm_flt)
                if norm_flt.startswith("loudnorm="):
                    used_loudnorm = True
            if norm_lim:
                need_limiter = True
            if norm_note:
                notes_list.append(norm_note)

        if info_out is not None and notes_list:
            info_out.append(", ".join(notes_list))

        pre_count = len(filters)

        if do_resample:
            af_res = (
                f"aresample={target_rate}:resampler=soxr:precision=24"
                if detect_soxr_support(ffmpeg)
                else f"aresample={target_rate}:resampler=swr:filter_size=32:phase_shift=10:kaiser_beta=9"
            )
            if output_format == "flac16":
                af_res += ":osf=s16:dither_method=triangular_hp"
            filters.append(af_res)
        elif output_format == "flac16":
            dither_stage = "aresample=osf=s16:dither_method=triangular_hp"
            if (used_arnndn or used_loudnorm) and source_rate:
                dither_stage = f"aresample={source_rate}:osf=s16:dither_method=triangular_hp"
            filters.append(dither_stage)
        elif (used_arnndn or used_loudnorm) and source_rate:
            filters.append(f"aresample={source_rate}")

        if clean == "enhance":
            filters.append(ENHANCE_POST_FILTER)

        air_split_idx = len(filters)
        if need_limiter:
            final_rate = (
                target_rate
                if (do_resample and target_rate)
                else (48000 if (sr_wav_path is not None or auto_musical_stem or demucs_musical) else (source_rate or 48000))
            )
            filters.append(
                _build_true_peak_limiter(final_rate, output_format, detect_soxr_support(ffmpeg))
            )

        if clean != "off":
            filters.append("asetpts=PTS-STARTPTS,afade=t=in:st=0:d=0.12:curve=cub")
            if duration_sec > 1.0:
                fade_out_st = max(0.2, duration_sec - 0.08)
                filters.append(f"afade=t=out:st={fade_out_st:.3f}:d=0.08:curve=cub")
        elif normalize or do_resample:
            filters.append("asetpts=PTS-STARTPTS,afade=t=in:st=0:d=0.025:curve=cub")

        if used_loudnorm and output_format in {"flac16", "flac24"}:
            filters.append("asetnsamples=n=4096:p=0")

        cmd = [
            ffmpeg, "-hide_banner", "-nostdin", "-nostats", "-progress", "pipe:1",
            "-threads", "0", "-filter_threads", str(max(4, (os.cpu_count() or 4) - 1)),
            "-y" if overwrite else "-n",
            "-i", str(source),
        ]
        if stem_paths is not None and auto_musical_stem and musical_cfg is not None:
            v_wav, i_wav = stem_paths
            assert vocal_ir_path is not None and room_ir_path is not None
            cmd += ["-i", str(v_wav), "-i", str(i_wav), "-i", str(vocal_ir_path), "-i", str(room_ir_path)]
            ir_v_idx, ir_r_idx = 3, 4
            next_in = 5

            voc_pre_parts = ["aresample=48000", "highpass=f=85:poles=2"]
            if float(musical_cfg.get("warmth_db", 0.0)) > 0.0:
                voc_pre_parts.append(f"equalizer=f=180:t=q:w=1.0:g={float(musical_cfg['warmth_db']):.2f}")
            voc_pre_parts.extend([
                "equalizer=f=3600:t=q:w=1.4:g=0.8",
                "equalizer=f=9500:t=q:w=0.9:g=0.6",
                "deesser=i=0.22:m=0.35:f=0.5:s=o",
                "asoftclip=type=tanh:threshold=0.78",
            ])
            voc_pre_chain = ",".join(voc_pre_parts)

            voc_ir_graph = _build_parallel_ir_stage(
                "voc_pre", ir_v_idx, 320, 6200, float(musical_cfg["vocal_wet"]), "voc_p"
            )
            inst_ir_graph = _build_parallel_ir_stage(
                "inst_pre", ir_r_idx, 320, 7000, float(musical_cfg["inst_wet"]), "inst_sp"
            )
            slev = float(musical_cfg.get("stereo_slev", 1.0))
            mb_hz = int(musical_cfg.get("mb_split_hz", 160))
            clarity_top = ",crystalizer=i=0.55:c=1" if musical_cfg.get("use_clarity") else ""
            if channels == 2:
                inst_tail_graph = (
                    f"[inst_sp]acrossover=split={mb_hz}:order=4th[i_sub][i_top];"
                    "[i_sub]pan=stereo|c0=0.5*c0+0.5*c1|c1=0.5*c0+0.5*c1[i_subm];"
                    f"[i_top]stereotools=mlev=1:slev={slev:.2f}{clarity_top}[i_topw];"
                    "[i_subm][i_topw]amix=inputs=2:normalize=0:duration=first[inst_p]"
                )
            else:
                inst_tail_graph = "[inst_sp]anull[inst_p]"

            makeup_db = 0.6 if (not normalize and stats is not None and -1.0 <= float(stats.get("true_peak_db", -99.0)) <= 0.0) else 0.0
            bus_filters = _build_musical_bus_filters(musical_cfg, makeup_db=makeup_db)
            stem_filters = [*filters[:pre_count], *bus_filters, *filters[pre_count:]]
            post_chain = ",".join(stem_filters) if stem_filters else "anull"

            if stem_air_wav is not None:
                cmd += ["-i", str(stem_air_wav)]
                air_idx = next_in
                xover_hz = _select_sr_xover_hz(stats, source, duration_sec)
                lo_chain = _build_sr_lo_chain(xover_hz)
                nv_gain_db, sr_slope = _compute_sr_match_and_slope(
                    source,
                    stem_air_wav,
                    duration_sec=duration_sec,
                    target_drop_db=None if sr_is_apbwe else 2.5,
                    xover_hz=xover_hz,
                    bright_extra_db=0.5 if musical_cfg.get("is_bright_mix") else 0.0,
                )
                hi_chain = _build_apbwe_hi_chain(nv_gain_db, xover_hz=xover_hz, slope_db_per_khz=sr_slope) if sr_is_apbwe else _build_novasr_hi_chain(nv_gain_db, xover_hz=xover_hz)
                fc_stem = (
                    f"[1:a:0]{voc_pre_chain}[voc_pre];"
                    f"{voc_ir_graph};"
                    "[2:a:0]aresample=48000,highpass=f=28:poles=2[inst_pre];"
                    f"{inst_ir_graph};"
                    f"{inst_tail_graph};"
                    f"[voc_p][inst_p]amix=inputs=2:normalize=0:duration=first,{lo_chain}[stem_base];"
                    f"[{air_idx}:a:0]{hi_chain}[air_hi];"
                    "[stem_base][air_hi]amix=inputs=2:normalize=0:duration=first[stem_mix];"
                    f"[stem_mix]{post_chain}[outa]"
                )
            else:
                fc_stem = (
                    f"[1:a:0]{voc_pre_chain}[voc_pre];"
                    f"{voc_ir_graph};"
                    "[2:a:0]aresample=48000,highpass=f=28:poles=2[inst_pre];"
                    f"{inst_ir_graph};"
                    f"{inst_tail_graph};"
                    "[voc_p][inst_p]amix=inputs=2:normalize=0:duration=first[stem_mix];"
                    f"[stem_mix]{post_chain}[outa]"
                )
            cmd += ["-filter_complex", fc_stem, "-map", "[outa]"]
        elif stem_paths is not None:
            v_wav, i_wav = stem_paths
            cmd += ["-i", str(v_wav), "-i", str(i_wav)]
            if stem_df3_used:
                voc_chain = (
                    "highpass=f=85:poles=2,"
                    "afftdn=nr=10:nf=-38:tn=1,"
                    "deesser=i=0.4:m=0.4:f=0.5:s=o,"
                    "equalizer=f=3200:t=q:w=1.2:g=1.2"
                )
                inst_chain = (
                    "aresample=48000,"
                    "highpass=f=28:poles=2,"
                    "equalizer=f=220:t=q:w=1.2:g=-1.5,"
                    "afftdn=nr=20:nf=-28:tn=1"
                )
            else:
                voc_chain = (
                    "highpass=f=85:poles=2,"
                    "afftdn=nr=24:nf=-24:tn=1,"
                    "compand=attacks=0.015:decays=0.20:points=-80/-100|-44/-58|-32/-32|0/0,"
                    "deesser=i=0.4:m=0.4:f=0.5:s=o,"
                    "equalizer=f=3200:t=q:w=1.2:g=1.2"
                )
                inst_chain = (
                    "highpass=f=28:poles=2,"
                    "equalizer=f=220:t=q:w=1.2:g=-1.5,"
                    "afftdn=nr=20:nf=-28:tn=1"
                )
            if clean == "master_ai" and channels == 2:
                inst_core = (
                    "aresample=48000,highpass=f=28:poles=2,"
                    "acrossover=split=120:order=4th[i_sub][i_top];"
                    "[i_sub]pan=stereo|c0=0.5*c0+0.5*c1|c1=0.5*c0+0.5*c1[i_subm];"
                    "[i_subm][i_top]amix=inputs=2:normalize=0:duration=first"
                )
                inst_tail = "equalizer=f=220:t=q:w=1.2:g=-1.2"
                inst_graph = f"[2:a:0]{inst_core}[i_mb];[i_mb]{inst_tail}[inst_p]"
            else:
                inst_graph = f"[2:a:0]{inst_chain}[inst_p]"
            post_chain = ",".join(filters) if filters else "anull"
            if stem_air_wav is not None:
                cmd += ["-i", str(stem_air_wav)]
                xover_hz = _select_sr_xover_hz(stats, source, duration_sec)
                lo_chain = _build_sr_lo_chain(xover_hz)
                nv_gain_db = _compute_novasr_match_db(source, stem_air_wav, duration_sec=duration_sec, target_drop_db=2.5, xover_hz=xover_hz)
                hi_chain = _build_novasr_hi_chain(nv_gain_db, xover_hz=xover_hz)
                fc_stem = (
                    f"[1:a:0]{voc_chain}[voc_p];"
                    f"{inst_graph};"
                    f"[voc_p][inst_p]amix=inputs=2:normalize=0:duration=first,{lo_chain}[stem_base];"
                    f"[3:a:0]{hi_chain}[air_hi];"
                    "[stem_base][air_hi]amix=inputs=2:normalize=0:duration=first[stem_mix];"
                    f"[stem_mix]{post_chain}[outa]"
                )
            else:
                fc_stem = (
                    f"[1:a:0]{voc_chain}[voc_p];"
                    f"{inst_graph};"
                    "[voc_p][inst_p]amix=inputs=2:normalize=0:duration=first[stem_mix];"
                    f"[stem_mix]{post_chain}[outa]"
                )
            cmd += ["-filter_complex", fc_stem, "-map", "[outa]"]
        elif demucs_paths is not None and demucs_musical and musical_cfg is not None:
            assert vocal_ir_path is not None and room_ir_path is not None
            cmd += [
                "-i", str(demucs_paths["vocals"]),
                "-i", str(demucs_paths["drums"]),
                "-i", str(demucs_paths["bass"]),
                "-i", str(demucs_paths["other"]),
                "-i", str(vocal_ir_path),
                "-i", str(room_ir_path),
            ]
            voc_parts = ["aresample=48000", "highpass=f=85:poles=2"]
            if float(musical_cfg.get("warmth_db", 0.0)) > 0.0:
                voc_parts.append(f"equalizer=f=180:t=q:w=1.0:g={float(musical_cfg['warmth_db']):.2f}")
            voc_parts.extend([
                "equalizer=f=3600:t=q:w=1.4:g=0.8",
                "equalizer=f=9500:t=q:w=0.9:g=0.6",
                "deesser=i=0.22:m=0.35:f=0.5:s=o",
                "asoftclip=type=tanh:threshold=0.78",
            ])
            voc_ir_graph = _build_parallel_ir_stage(
                "voc_pre", 5, 320, 6200, float(musical_cfg.get("vocal_wet", 0.09)), "voc_p"
            )
            oth_ir_graph = _build_parallel_ir_stage(
                "oth_pre", 6, 320, 7000, float(musical_cfg.get("inst_wet", 0.05)), "oth_sp"
            )
            drm_graph = (
                "[2:a:0]aresample=48000,highpass=f=30:poles=2,"
                "acrossover=split=120:order=4th[d_sub][d_top];"
                "[d_sub]pan=stereo|c0=0.5*c0+0.5*c1|c1=0.5*c0+0.5*c1[d_subm];"
                "[d_top]crystalizer=i=0.65:c=1[d_topp];"
                "[d_subm][d_topp]amix=inputs=2:normalize=0:duration=first[drm_p]"
            )
            bas_chain = (
                "aresample=48000,highpass=f=28:poles=2,lowpass=f=320:poles=2,"
                "pan=stereo|c0=0.5*c0+0.5*c1|c1=0.5*c0+0.5*c1,"
                "equalizer=f=220:t=q:w=1.2:g=-1.2"
            )
            oth_slev = max(1.10, float(musical_cfg.get("stereo_slev", 1.14)))
            makeup_db = 0.6 if (not normalize and stats is not None and -1.0 <= float(stats.get("true_peak_db", -99.0)) <= 0.0) else 0.0
            bus_filters = _build_musical_bus_filters(musical_cfg, makeup_db=makeup_db)
            dem_filters = [*filters[:pre_count], *bus_filters, *filters[pre_count:]]
            post_chain = ",".join(dem_filters) if dem_filters else "anull"
            if stem_air_wav is not None:
                cmd += ["-i", str(stem_air_wav)]
                xover_hz = _select_sr_xover_hz(stats, source, duration_sec)
                lo_chain = _build_sr_lo_chain(xover_hz)
                nv_gain_db, sr_slope = _compute_sr_match_and_slope(
                    source,
                    stem_air_wav,
                    duration_sec=duration_sec,
                    target_drop_db=None if sr_is_apbwe else 2.5,
                    xover_hz=xover_hz,
                    bright_extra_db=0.5 if musical_cfg.get("is_bright_mix") else 0.0,
                )
                hi_chain = _build_apbwe_hi_chain(nv_gain_db, xover_hz=xover_hz, slope_db_per_khz=sr_slope) if sr_is_apbwe else _build_novasr_hi_chain(nv_gain_db, xover_hz=xover_hz)
                fc_dem = (
                    f"[1:a:0]{','.join(voc_parts)}[voc_pre];"
                    f"{voc_ir_graph};"
                    f"{drm_graph};"
                    f"[3:a:0]{bas_chain}[bas_p];"
                    "[4:a:0]aresample=48000,highpass=f=80:poles=2[oth_pre];"
                    f"{oth_ir_graph};"
                    f"[oth_sp]stereotools=mlev=1:slev={oth_slev:.2f}[oth_p];"
                    f"[voc_p][drm_p][bas_p][oth_p]amix=inputs=4:normalize=0:duration=first,{lo_chain}[stem_base];"
                    f"[7:a:0]{hi_chain}[air_hi];"
                    "[stem_base][air_hi]amix=inputs=2:normalize=0:duration=first[stem_mix];"
                    f"[stem_mix]{post_chain}[outa]"
                )
            else:
                fc_dem = (
                    f"[1:a:0]{','.join(voc_parts)}[voc_pre];"
                    f"{voc_ir_graph};"
                    f"{drm_graph};"
                    f"[3:a:0]{bas_chain}[bas_p];"
                    "[4:a:0]aresample=48000,highpass=f=80:poles=2[oth_pre];"
                    f"{oth_ir_graph};"
                    f"[oth_sp]stereotools=mlev=1:slev={oth_slev:.2f}[oth_p];"
                    "[voc_p][drm_p][bas_p][oth_p]amix=inputs=4:normalize=0:duration=first[stem_mix];"
                    f"[stem_mix]{post_chain}[outa]"
                )
            cmd += ["-filter_complex", fc_dem, "-map", "[outa]"]
        elif demucs_paths is not None:
            cmd += [
                "-i", str(demucs_paths["vocals"]),
                "-i", str(demucs_paths["drums"]),
                "-i", str(demucs_paths["bass"]),
                "-i", str(demucs_paths["other"]),
            ]
            if stem_df3_used:
                voc_chain = (
                    "highpass=f=85:poles=2,"
                    "afftdn=nr=10:nf=-38:tn=1,"
                    "deesser=i=0.4:m=0.4:f=0.5:s=o,"
                    "equalizer=f=3200:t=q:w=1.2:g=1.2"
                )
                drm_chain = "aresample=48000,highpass=f=30:poles=2,afftdn=nr=10:nf=-38:tn=1"
                bas_chain = (
                    "aresample=48000,highpass=f=28:poles=2,lowpass=f=300:poles=2,"
                    "pan=stereo|c0=0.5*c0+0.5*c1|c1=0.5*c0+0.5*c1,"
                    "equalizer=f=220:t=q:w=1.2:g=-1.5"
                )
                oth_chain = "aresample=48000,highpass=f=80:poles=2,equalizer=f=240:t=q:w=1.2:g=-1.2,afftdn=nr=16:nf=-32:tn=1"
            else:
                voc_chain = (
                    "highpass=f=85:poles=2,"
                    "afftdn=nr=22:nf=-25:tn=1,"
                    "compand=attacks=0.015:decays=0.20:points=-80/-100|-44/-58|-32/-32|0/0,"
                    "deesser=i=0.4:m=0.4:f=0.5:s=o,"
                    "equalizer=f=3200:t=q:w=1.2:g=1.2"
                )
                drm_chain = "highpass=f=30:poles=2,afftdn=nr=10:nf=-38:tn=1"
                bas_chain = (
                    "highpass=f=28:poles=2,lowpass=f=300:poles=2,"
                    "pan=stereo|c0=0.5*c0+0.5*c1|c1=0.5*c0+0.5*c1,"
                    "equalizer=f=220:t=q:w=1.2:g=-1.5"
                )
                oth_chain = "highpass=f=80:poles=2,equalizer=f=240:t=q:w=1.2:g=-1.2,afftdn=nr=16:nf=-32:tn=1"
            post_chain = ",".join(filters) if filters else "anull"
            fc_dem = (
                f"[1:a:0]{voc_chain}[voc_p];"
                f"[2:a:0]{drm_chain}[drm_p];"
                f"[3:a:0]{bas_chain}[bas_p];"
                f"[4:a:0]{oth_chain}[oth_p];"
                "[voc_p][drm_p][bas_p][oth_p]amix=inputs=4:normalize=0:duration=first[stem_mix];"
                f"[stem_mix]{post_chain}[outa]"
            )
            cmd += ["-filter_complex", fc_dem, "-map", "[outa]"]
        elif sr_wav_path is not None:
            cmd += ["-i", str(sr_wav_path)]
            if auto_neural_full:
                fc_base = "[1:a:0]highpass=f=20:poles=2[sr_out]"
            elif sr_use_fir_crossover and stem_air_wav is not None:
                cmd += ["-i", str(stem_air_wav)]
                xover_hz = _select_sr_xover_hz(stats, source, duration_sec)
                lo_chain = _build_sr_lo_chain(xover_hz)
                nv_gain_db, sr_slope = _compute_sr_match_and_slope(
                    sr_wav_path,
                    stem_air_wav,
                    duration_sec=duration_sec,
                    target_drop_db=None if sr_is_apbwe else 2.5,
                    xover_hz=xover_hz,
                    bright_extra_db=0.5 if (musical_cfg and musical_cfg.get("is_bright_mix")) else 0.0,
                )
                hi_chain = _build_apbwe_hi_chain(nv_gain_db, xover_hz=xover_hz, slope_db_per_khz=sr_slope) if sr_is_apbwe else _build_novasr_hi_chain(nv_gain_db, xover_hz=xover_hz)
                fc_base = (
                    f"[1:a:0]highpass=f=20:poles=2,{lo_chain}[lo];"
                    f"[2:a:0]{hi_chain}[hi];"
                    "[lo][hi]amix=inputs=2:normalize=0:duration=first[sr_out]"
                )
            elif sr_use_fir_crossover:
                xover_hz = _select_sr_xover_hz(stats, source, duration_sec)
                lo_chain = _build_sr_lo_chain(xover_hz)
                nv_gain_db, sr_slope = _compute_sr_match_and_slope(
                    source,
                    sr_wav_path,
                    duration_sec=duration_sec,
                    target_drop_db=None if sr_is_apbwe else 2.5,
                    xover_hz=xover_hz,
                    bright_extra_db=0.5 if (musical_cfg and musical_cfg.get("is_bright_mix")) else 0.0,
                )
                hi_chain = _build_apbwe_hi_chain(nv_gain_db, xover_hz=xover_hz, slope_db_per_khz=sr_slope) if sr_is_apbwe else _build_novasr_hi_chain(nv_gain_db, xover_hz=xover_hz)
                fc_base = (
                    f"[0:a:0]aresample=48000,highpass=f=20:poles=2,{lo_chain}[lo];"
                    f"[1:a:0]{hi_chain}[hi];"
                    "[lo][hi]amix=inputs=2:normalize=0:duration=first[sr_out]"
                )
            else:
                fc_base = (
                    "[0:a:0]aresample=48000,highpass=f=20:poles=2,"
                    "afftdn=nr=22:nf=-25:tn=1,lowpass=f=13000:poles=2,lowpass=f=13000:poles=2[lo];"
                    "[1:a:0]highpass=f=13000:poles=2,highpass=f=13000:poles=2,afftdn=nr=12:nf=-34:tn=1[hi];"
                    "[lo][hi]amix=inputs=2:normalize=0:duration=first[sr_out]"
                )
            if auto_musical_stream and musical_cfg is not None and room_ir_path is not None:
                ir_r_idx = 3 if (sr_use_fir_crossover and stem_air_wav is not None) else 2
                cmd += ["-i", str(room_ir_path)]
                pre_chain = ",".join(filters[:pre_count]) if pre_count else "anull"
                makeup_db = 0.6 if (not normalize and stats is not None and -1.0 <= float(stats.get("true_peak_db", -99.0)) <= 0.0) else 0.0
                bus_chain = ",".join(_build_musical_bus_filters(musical_cfg, makeup_db=makeup_db)) or "anull"
                post_chain = ",".join(filters[pre_count:]) if len(filters) > pre_count else "anull"
                ir_graph = _build_parallel_ir_stage(
                    "sr_pre", ir_r_idx, 320, 6000, float(musical_cfg["full_wet"]), "m_sp"
                )
                slev = float(musical_cfg.get("stereo_slev", 1.0)) if not use_mono_bass else stereo_width
                mb_hz = int(musical_cfg.get("mb_split_hz", 160))
                if channels == 2:
                    ms_graph = (
                        f"[m_bus]acrossover=split={mb_hz}:order=4th[sub][top];"
                        "[sub]pan=stereo|c0=0.5*c0+0.5*c1|c1=0.5*c0+0.5*c1[subm];"
                        f"[top]stereotools=mlev=1:slev={slev:.2f}[topw];"
                        "[subm][topw]amix=inputs=2:normalize=0:duration=first[ms]"
                    )
                else:
                    ms_graph = "[m_bus]anull[ms]"
                fc_ms = (
                    f"{fc_base};"
                    f"[sr_out]{pre_chain}[sr_pre];"
                    f"{ir_graph};"
                    f"[m_sp]{bus_chain}[m_bus];"
                    f"{ms_graph};"
                    f"[ms]{post_chain}[outa]"
                )
                cmd += ["-filter_complex", fc_ms, "-map", "[outa]"]
            elif use_mono_bass:
                pre_chain = ",".join(filters[:pre_count]) if pre_count else "anull"
                post_chain = ",".join(filters[pre_count:]) if len(filters) > pre_count else "anull"
                fc_ms = (
                    f"{fc_base};"
                    f"[sr_out]{pre_chain}[pre];"
                    "[pre]acrossover=split=120:order=4th[sub][top];"
                    "[sub]pan=stereo|c0=0.5*c0+0.5*c1|c1=0.5*c0+0.5*c1[subm];"
                    f"[top]stereotools=mlev=1:slev={stereo_width:.2f}[topw];"
                    "[subm][topw]amix=inputs=2:normalize=0:duration=first[ms];"
                    f"[ms]{post_chain}[outa]"
                )
                cmd += ["-filter_complex", fc_ms, "-map", "[outa]"]
            else:
                post_chain = ",".join(filters) if filters else "anull"
                cmd += ["-filter_complex", f"{fc_base};[sr_out]{post_chain}[outa]", "-map", "[outa]"]
        elif auto_musical_stream and musical_cfg is not None and room_ir_path is not None:
            cmd += ["-i", str(room_ir_path)]
            pre_chain = ",".join(filters[:pre_count]) if pre_count else "anull"
            makeup_db = 0.6 if (not normalize and stats is not None and -1.0 <= float(stats.get("true_peak_db", -99.0)) <= 0.0) else 0.0
            bus_chain = ",".join(_build_musical_bus_filters(musical_cfg, makeup_db=makeup_db)) or "anull"
            ir_graph = _build_parallel_ir_stage(
                "m_pre", 1, 320, 6000, float(musical_cfg["full_wet"]), "m_sp"
            )
            slev = float(musical_cfg.get("stereo_slev", 1.0)) if not use_mono_bass else stereo_width
            mb_hz = int(musical_cfg.get("mb_split_hz", 160))
            if channels == 2:
                ms_graph = (
                    f"[m_bus]acrossover=split={mb_hz}:order=4th[sub][top];"
                    "[sub]pan=stereo|c0=0.5*c0+0.5*c1|c1=0.5*c0+0.5*c1[subm];"
                    f"[top]stereotools=mlev=1:slev={slev:.2f}[topw];"
                    "[subm][topw]amix=inputs=2:normalize=0:duration=first[ms]"
                )
            else:
                ms_graph = "[m_bus]anull[ms]"
            if auto_air_polish and air_split_idx > pre_count:
                post_before_air = ",".join(filters[pre_count:air_split_idx]) if air_split_idx > pre_count else "anull"
                post_after_air = ",".join(filters[air_split_idx:]) if len(filters) > air_split_idx else "anull"
                fc_ms = (
                    f"[0:a:0]{pre_chain}[m_pre];"
                    f"{ir_graph};"
                    f"[m_sp]{bus_chain}[m_bus];"
                    f"{ms_graph};"
                    f"[ms]{post_before_air},{_AIR_EXT_BRANCH}[aired];"
                    f"[aired]{post_after_air}[outa]"
                )
            else:
                post_chain = ",".join(filters[pre_count:]) if len(filters) > pre_count else "anull"
                fc_ms = (
                    f"[0:a:0]{pre_chain}[m_pre];"
                    f"{ir_graph};"
                    f"[m_sp]{bus_chain}[m_bus];"
                    f"{ms_graph};"
                    f"[ms]{post_chain}[outa]"
                )
            cmd += ["-filter_complex", fc_ms, "-map", "[outa]"]
        elif use_mono_bass:
            mb_freq = 100 if clean == "auto" else 120
            pre_chain = ",".join(filters[:pre_count]) if pre_count else "anull"
            if auto_air_polish and air_split_idx > pre_count:
                post_before_air = ",".join(filters[pre_count:air_split_idx]) if air_split_idx > pre_count else "anull"
                post_after_air = ",".join(filters[air_split_idx:]) if len(filters) > air_split_idx else "anull"
                fc_ms = (
                    f"[0:a:0]{pre_chain}[pre];"
                    f"[pre]acrossover=split={mb_freq}:order=4th[sub][top];"
                    "[sub]pan=stereo|c0=0.5*c0+0.5*c1|c1=0.5*c0+0.5*c1[subm];"
                    f"[top]stereotools=mlev=1:slev={stereo_width:.2f}[topw];"
                    "[subm][topw]amix=inputs=2:normalize=0:duration=first[ms];"
                    f"[ms]{post_before_air},{_AIR_EXT_BRANCH}[aired];"
                    f"[aired]{post_after_air}[outa]"
                )
            else:
                post_chain = ",".join(filters[pre_count:]) if len(filters) > pre_count else "anull"
                fc_ms = (
                    f"[0:a:0]{pre_chain}[pre];"
                    f"[pre]acrossover=split={mb_freq}:order=4th[sub][top];"
                    "[sub]pan=stereo|c0=0.5*c0+0.5*c1|c1=0.5*c0+0.5*c1[subm];"
                    f"[top]stereotools=mlev=1:slev={stereo_width:.2f}[topw];"
                    "[subm][topw]amix=inputs=2:normalize=0:duration=first[ms];"
                    f"[ms]{post_chain}[outa]"
                )
            cmd += ["-filter_complex", fc_ms, "-map", "[outa]"]
        elif auto_air_polish:
            pre_air = ",".join(filters[:air_split_idx]) if air_split_idx else "anull"
            post_air = ",".join(filters[air_split_idx:]) if len(filters) > air_split_idx else "anull"
            fc_air = (
                f"[0:a:0]{pre_air},{_AIR_EXT_BRANCH}[aired];"
                f"[aired]{post_air}[outa]"
            )
            cmd += ["-filter_complex", fc_air, "-map", "[outa]"]
        else:
            cmd += ["-map", "0:a:0"]
            if filters:
                cmd += ["-af", ",".join(filters)]

        cmd += ["-map_metadata", "0"]
        if output_format != "opus" and info.get("has_cover"):
            cmd += ["-map", "0:v:0", "-c:v", "copy", "-disposition:v:0", "attached_pic"]
        else:
            cmd += ["-vn"]
        if do_resample:
            cmd += ["-ar", str(target_rate)]
        elif sr_wav_path is not None or auto_musical_stem or demucs_musical:
            cmd += ["-ar", "48000"]

        if output_format == "flac16":
            cmd += ["-c:a", "flac", "-compression_level", "1", "-sample_fmt", "s16"]
        elif output_format == "flac24":
            cmd += ["-c:a", "flac", "-compression_level", "1", "-sample_fmt", "s32", "-bits_per_raw_sample", "24"]
        elif output_format == "m4a":
            cmd += ["-c:a", "aac", "-b:a", "256k"]
        elif output_format == "opus":
            cmd += ["-c:a", "libopus", "-b:a", "192k", "-vbr", "on", "-compression_level", "10"]

        cmd.append(str(dest))

        lrc_ex: ThreadPoolExecutor | None = None
        lrc_fut: Any = None
        if package_rar:
            import lrc_packager

            lrc_ex = ThreadPoolExecutor(max_workers=1)
            lrc_fut = lrc_ex.submit(lrc_packager.prefetch_track_lyrics, source)

        proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
            creationflags=_SUBPROCESS_FLAGS,
        )
        if proc_registry is not None:
            if proc_lock is not None:
                with proc_lock:
                    proc_registry.append(proc)
            else:
                proc_registry.append(proc)

        stderr_chunks: list[str] = []

        def _drain_stderr() -> None:
            if proc.stderr is not None:
                stderr_chunks.append(proc.stderr.read())

        err_thread = threading.Thread(target=_drain_stderr, daemon=True)
        err_thread.start()

        current_speed = ""
        try:
            if proc.stdout is not None:
                for raw_line in proc.stdout:
                    if cancel_event and cancel_event.is_set():
                        _kill_process_tree(proc)
                        break
                    line = raw_line.strip()
                    if line.startswith("speed="):
                        current_speed = line.split("=", 1)[1].strip()
                    elif line.startswith("out_time_us=") and progress_cb and duration_sec > 0:
                        try:
                            us = int(line.split("=", 1)[1])
                            pct = min(99.9, max(0.0, (us / (duration_sec * 1_000_000.0)) * 100.0))
                            if sr_wav_path is not None or stem_paths is not None or demucs_paths is not None:
                                pct = 75.0 + pct * 0.25
                            progress_cb(pct, current_speed)
                        except ValueError:
                            pass
            proc.wait()
            err_thread.join(timeout=2.0)
        finally:
            if proc_registry is not None:
                if proc_lock is not None:
                    with proc_lock:
                        if proc in proc_registry:
                            proc_registry.remove(proc)
                elif proc in proc_registry:
                    proc_registry.remove(proc)

        if cancel_event and cancel_event.is_set():
            dest.unlink(missing_ok=True)
            raise InterruptedError("Đã hủy")

        if proc.returncode:
            dest.unlink(missing_ok=True)
            message = "".join(stderr_chunks).strip()
            raise RuntimeError(message or "FFmpeg xử lý thất bại")

        if export_stems:
            stem_export_map: dict[str, Path] | None = None
            if stem_paths is not None:
                stem_export_map = {"vocals": stem_paths[0], "instrumental": stem_paths[1]}
            elif demucs_paths is not None:
                stem_export_map = demucs_paths
            if stem_export_map:
                _export_stem_files(
                    stem_export_map,
                    folder / f"{source.stem}_stems",
                    ffmpeg,
                    output_format,
                    target_rate,
                    overwrite=overwrite,
                )
        if package_rar:
            import lrc_packager

            if progress_cb:
                progress_cb(98.0, "lyric + RAR")
            prefetched = None
            if lrc_fut is not None:
                try:
                    prefetched = lrc_fut.result()
                except Exception:
                    prefetched = None
            if lrc_ex is not None:
                lrc_ex.shutdown(wait=False)
            rar_path, pkg_note = lrc_packager.package_track_to_rar(
                dest, dest.parent, source_path=source, overwrite=overwrite, prefetched=prefetched
            )
            if info_out is not None:
                if info_out:
                    info_out[0] = f"{info_out[0]}, {pkg_note}"
                else:
                    info_out.append(pkg_note)
            return rar_path
        elif lrc_ex is not None:
            lrc_ex.shutdown(wait=False)
        return dest
    finally:
        if temp_ctx is not None:
            temp_ctx.cleanup()


def collect_audio_entries(paths: Iterable[Path]) -> list[tuple[Path, Path | None]]:
    """Expand files and folders recursively into (file_path, root_dir_or_None) tuples."""
    entries: list[tuple[Path, Path | None]] = []
    seen: set[Path] = set()
    for raw in paths:
        target = raw.expanduser().resolve()
        if not target.exists():
            raise FileNotFoundError(f"Không tìm thấy: {raw}")
        if target.is_file():
            if target.suffix.lower() not in SUPPORTED_EXTENSIONS:
                raise ValueError(f"Định dạng không hỗ trợ: {target.name}")
            if target not in seen:
                seen.add(target)
                entries.append((target, None))
        elif target.is_dir():
            for p in sorted(target.rglob("*"), key=lambda x: str(x).lower()):
                if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS and p not in seen:
                    seen.add(p)
                    entries.append((p, target))
    return entries


def collect_audio_files(paths: Iterable[Path]) -> list[Path]:
    """Expand files and folders recursively into a deduplicated list of audio files."""
    return [p for p, _ in collect_audio_entries(paths)]


def _resolve_batch_output_dir(
    src: Path,
    root_dir: Path | None,
    base_out_dir: Path | None,
    keep_tree: bool,
) -> Path | None:
    """Resolve output directory, preserving folder tree under base_out_dir when requested."""
    if base_out_dir is not None and keep_tree and root_dir is not None:
        try:
            rel = src.parent.relative_to(root_dir)
            return base_out_dir / root_dir.name / rel
        except ValueError:
            return base_out_dir
    return base_out_dir


def _export_stem_files(
    stems: dict[str, Path],
    dest_stem_dir: Path,
    ffmpeg: str,
    output_format: str,
    target_rate: int | None,
    overwrite: bool = False,
) -> list[Path]:
    """Encode separated AI stem WAVs into dest_stem_dir using the chosen output_format."""
    ext = OUTPUT_FORMATS[output_format]["ext"]
    dest_stem_dir.mkdir(parents=True, exist_ok=True)
    exported: list[Path] = []
    for name, wav_path in stems.items():
        out_path = dest_stem_dir / f"{name}.{ext}"
        if out_path.exists() and not overwrite:
            exported.append(out_path)
            continue
        cmd = [ffmpeg, "-hide_banner", "-nostdin", "-y", "-v", "error", "-i", str(wav_path)]
        if target_rate:
            cmd += ["-ar", str(target_rate)]
        if output_format == "flac16":
            cmd += ["-c:a", "flac", "-compression_level", "1", "-sample_fmt", "s16"]
        elif output_format == "flac24":
            cmd += ["-c:a", "flac", "-compression_level", "1", "-sample_fmt", "s32", "-bits_per_raw_sample", "24"]
        elif output_format == "m4a":
            cmd += ["-c:a", "aac", "-b:a", "256k"]
        elif output_format == "opus":
            cmd += ["-c:a", "libopus", "-b:a", "192k", "-vbr", "on", "-compression_level", "10"]
        cmd.append(str(out_path))
        res = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", creationflags=_SUBPROCESS_FLAGS)
        if res.returncode:
            out_path.unlink(missing_ok=True)
            raise RuntimeError(res.stderr.strip() or f"Xuất stem {name} thất bại")
        exported.append(out_path)
    return exported


def _batch_max_workers(clean: str) -> int:
    """Limit concurrent workers to 1 for heavy AI/GPU modes to avoid contention."""
    if clean in {"auto", "master_ai", "stem_hq", "stem_roformer", "stem_pro", "stem_demucs", "musical_4stem", "restore_pro", "ai_novasr", "ai_apbwe", "ai_apollo", "ai_sr", "dereverb"}:
        return 1
    return min(4, os.cpu_count() or 1)


def _write_batch_report(
    report_dir: Path,
    header: str,
    ok_lines: list[str],
    skip_lines: list[str],
    err_lines: list[str],
) -> Path:
    """Write a UTF-8 batch summary report to batch_report.txt."""
    report_dir.mkdir(parents=True, exist_ok=True)
    report_path = report_dir / "batch_report.txt"
    ts = time.strftime("%Y-%m-%d %H:%M:%S")
    sections = [
        f"=== Audio Upsampler Batch Report ({ts}) ===",
        header,
        "",
        f"[THÀNH CÔNG: {len(ok_lines)}]",
        *(ok_lines or ["(không có)"]),
        "",
        f"[BỎ QUA: {len(skip_lines)}]",
        *(skip_lines or ["(không có)"]),
        "",
        f"[LỖI: {len(err_lines)}]",
        *(err_lines or ["(không có)"]),
        "",
    ]
    report_path.write_text("\n".join(sections), encoding="utf-8")
    return report_path


def _format_eta(seconds: float) -> str:
    """Format remaining seconds as a compact human-readable ETA string."""
    sec = max(0, int(round(seconds)))
    if sec < 60:
        return f"~{sec}s"
    if sec < 3600:
        m, s = divmod(sec, 60)
        return f"~{m}m{s:02d}s"
    h, rem = divmod(sec, 3600)
    return f"~{h}h{rem // 60:02d}m"


class UpsampleApp(tk.Tk):
    """Minimal Tkinter GUI with live progress %, ETA, and safe process-tree cancellation."""

    def __init__(self) -> None:
        super().__init__()
        self.title("Audio Upsampler & Phục chế AI")
        self.geometry("760x610")
        self.minsize(680, 530)

        self.entries: list[tuple[Path, Path | None]] = []
        self.files: list[Path] = []
        self.yt_count_var = tk.StringVar(value="0 link")
        self.output_var = tk.StringVar()
        self.rate_var = tk.StringVar(value="48000 Hz")
        self.format_var = tk.StringVar(value=OUTPUT_FORMATS["flac16"]["label"])
        self.clean_var = tk.StringVar(value="Tự động (Thông minh)")
        self.normalize_var = tk.BooleanVar(value=False)
        self.overwrite_var = tk.BooleanVar(value=False)
        self.keep_tree_var = tk.BooleanVar(value=True)
        self.resume_var = tk.BooleanVar(value=True)
        self.export_stems_var = tk.BooleanVar(value=False)
        self.ai_shifts_var = tk.BooleanVar(value=False)
        self.package_rar_var = tk.BooleanVar(value=True)
        self.ref_var = tk.StringVar()
        self.desc_var = tk.StringVar(value=CLEAN_DESCRIPTIONS["auto"])
        self.status_var = tk.StringVar(value="Kéo-thả tệp/thư mục, thêm tệp hoặc dán link YouTube rồi bấm Bắt đầu.")

        self._running = False
        self._last_output_dir: Path | None = None
        self._cancel_event = threading.Event()
        self._proc_lock = threading.Lock()
        self._active_procs: list[subprocess.Popen[str]] = []
        self._dnd_hwnd: int | None = None
        self._dnd_orig_wndproc: Any = None
        self._dnd_proc: Any = None

        frame = ttk.Frame(self, padding=14)
        frame.pack(fill="both", expand=True)

        ttk.Label(frame, text="Audio Upsampler & Phục chế AI", font=("Segoe UI", 14, "bold")).pack(anchor="w")
        ttk.Label(frame, text=get_ai_runtime_summary(), foreground="#1a6e38", font=("Segoe UI", 9)).pack(anchor="w")

        btn_row = ttk.Frame(frame)
        btn_row.pack(fill="x", pady=8)
        ttk.Button(btn_row, text="Thêm tệp...", command=self._add_files).pack(side="left")
        ttk.Button(btn_row, text="Thêm thư mục...", command=self._add_folder).pack(side="left", padx=6)
        ttk.Button(btn_row, text="Xóa danh sách", command=self._clear).pack(side="left")

        yt_frame = ttk.Frame(frame)
        yt_frame.pack(fill="x", pady=(0, 8))
        yt_hdr = ttk.Frame(yt_frame)
        yt_hdr.pack(fill="x", pady=(0, 3))
        ttk.Label(yt_hdr, text="Link YouTube (dán nhiều link, mỗi dòng 1 link):").pack(side="left")
        ttk.Label(yt_hdr, textvariable=self.yt_count_var, foreground="#1a6e38", font=("Segoe UI", 9, "bold")).pack(side="right")

        yt_body = ttk.Frame(yt_frame)
        yt_body.pack(fill="x")
        yt_text_wrap = ttk.Frame(yt_body)
        yt_text_wrap.pack(side="left", fill="both", expand=True)
        self.yt_text = tk.Text(yt_text_wrap, height=3, wrap="none")
        yt_sb = ttk.Scrollbar(yt_text_wrap, orient="vertical", command=self.yt_text.yview)
        self.yt_text.configure(yscrollcommand=yt_sb.set)
        self.yt_text.pack(side="left", fill="both", expand=True)
        yt_sb.pack(side="right", fill="y")
        self.yt_text.bind("<KeyRelease>", self._update_yt_count)
        self.yt_text.bind("<<Paste>>", lambda _e: self.after(10, self._update_yt_count))

        yt_btns = ttk.Frame(yt_body)
        yt_btns.pack(side="left", padx=(8, 0), fill="y")
        self.yt_load_btn = ttk.Button(yt_btns, text="Nạp file .txt...", command=self._load_yt_file)
        self.yt_load_btn.pack(fill="x", pady=(0, 3))
        ttk.Button(yt_btns, text="Xóa link", command=self._clear_yt).pack(fill="x")

        self.listbox = tk.Listbox(frame, height=10, selectmode=tk.EXTENDED)
        self.listbox.pack(fill="both", expand=True)

        opt_row1 = ttk.Frame(frame)
        opt_row1.pack(fill="x", pady=(8, 4))
        ttk.Label(opt_row1, text="Đầu ra:").pack(side="left")
        ttk.Combobox(
            opt_row1, textvariable=self.format_var, state="readonly",
            values=tuple(FORMAT_LABEL_TO_KEY.keys()), width=23,
        ).pack(side="left", padx=(6, 12))
        ttk.Label(opt_row1, text="Sample rate:").pack(side="left")
        ttk.Combobox(
            opt_row1, textvariable=self.rate_var, state="readonly",
            values=("Giữ nguyên", "48000 Hz", "88200 Hz", "96000 Hz", "176400 Hz", "192000 Hz"), width=12,
        ).pack(side="left", padx=(6, 12))
        ttk.Checkbutton(opt_row1, text="Chuẩn hóa -14 LUFS", variable=self.normalize_var).pack(side="left")
        ttk.Checkbutton(opt_row1, text="Ghi đè", variable=self.overwrite_var).pack(side="left", padx=(10, 0))

        opt_row2 = ttk.Frame(frame)
        opt_row2.pack(fill="x", pady=(0, 4))
        ttk.Label(opt_row2, text="Xử lý âm thanh:").pack(side="left")
        clean_cb = ttk.Combobox(
            opt_row2, textvariable=self.clean_var, state="readonly",
            values=tuple(CLEAN_LABEL_TO_KEY.keys()), width=24,
        )
        clean_cb.pack(side="left", padx=(6, 10))
        clean_cb.bind("<<ComboboxSelected>>", self._on_clean_change)
        ttk.Label(opt_row2, textvariable=self.desc_var, foreground="#444444", wraplength=415).pack(side="left", fill="x")

        opt_row_batch = ttk.Frame(frame)
        opt_row_batch.pack(fill="x", pady=(0, 4))
        ttk.Checkbutton(opt_row_batch, text="Giữ cấu trúc thư mục con", variable=self.keep_tree_var).pack(side="left")
        ttk.Checkbutton(
            opt_row_batch, text="Bỏ qua file đã xong (Resume)", variable=self.resume_var
        ).pack(side="left", padx=(14, 0))
        ttk.Checkbutton(
            opt_row_batch, text="Lưu riêng các lớp AI (Export Stems)", variable=self.export_stems_var
        ).pack(side="left", padx=(14, 0))
        ttk.Checkbutton(
            opt_row_batch, text="AI siêu nét (2x Shift)", variable=self.ai_shifts_var
        ).pack(side="left", padx=(14, 0))

        opt_row_rar = ttk.Frame(frame)
        opt_row_rar.pack(fill="x", pady=(0, 4))
        ttk.Checkbutton(
            opt_row_rar,
            text="Đóng gói .RAR (<Tên bài> - <Ca sĩ chính>.rar chứa Nhạc + Lyric .lrc + Cover)",
            variable=self.package_rar_var,
        ).pack(side="left")

        out_row = ttk.Frame(frame)
        out_row.pack(fill="x", pady=(4, 4))
        ttk.Label(out_row, text="Thư mục xuất:").pack(side="left")
        ttk.Entry(out_row, textvariable=self.output_var).pack(side="left", fill="x", expand=True, padx=6)
        ttk.Button(out_row, text="Chọn...", command=self._browse_out).pack(side="left")
        ttk.Button(out_row, text="Mở thư mục", command=self._open_out_dir).pack(side="left", padx=(6, 0))

        ref_row = ttk.Frame(frame)
        ref_row.pack(fill="x", pady=(0, 8))
        ttk.Label(ref_row, text="Bài mẫu (tùy chọn):").pack(side="left")
        ttk.Entry(ref_row, textvariable=self.ref_var).pack(side="left", fill="x", expand=True, padx=6)
        ttk.Button(ref_row, text="Chọn...", command=self._browse_ref).pack(side="left")
        ttk.Button(ref_row, text="Xóa", command=lambda: self.ref_var.set("")).pack(side="left", padx=(6, 0))

        act_row = ttk.Frame(frame)
        act_row.pack(fill="x", pady=(0, 6))
        self.bar = ttk.Progressbar(act_row, mode="determinate")
        self.bar.pack(side="left", fill="x", expand=True, padx=(0, 8))
        self.start_btn = ttk.Button(act_row, text="Bắt đầu", command=self._start)
        self.start_btn.pack(side="left")
        self.cancel_btn = ttk.Button(act_row, text="Hủy", command=self._cancel, state="disabled")
        self.cancel_btn.pack(side="left", padx=(6, 0))

        ttk.Label(frame, textvariable=self.status_var).pack(anchor="w")
        self.protocol("WM_DELETE_WINDOW", self._on_close)
        if os.name == "nt":
            self.update_idletasks()
            self._enable_win32_drag_drop()

    def _enable_win32_drag_drop(self) -> None:
        """Enable native Windows Explorer file/folder drag & drop via WM_DROPFILES."""
        try:
            import ctypes
            from ctypes import wintypes

            user32 = ctypes.windll.user32
            shell32 = ctypes.windll.shell32
            hwnd = user32.GetParent(self.winfo_id()) or self.winfo_id()
            if not hwnd:
                return

            shell32.DragAcceptFiles(wintypes.HWND(hwnd), True)
            GWLP_WNDPROC = -4
            WM_DROPFILES = 0x0233

            WNDPROC = ctypes.WINFUNCTYPE(
                ctypes.c_ssize_t, wintypes.HWND, wintypes.UINT, wintypes.WPARAM, wintypes.LPARAM
            )
            user32.CallWindowProcW.argtypes = [
                ctypes.c_void_p, wintypes.HWND, wintypes.UINT, wintypes.WPARAM, wintypes.LPARAM
            ]
            user32.CallWindowProcW.restype = ctypes.c_ssize_t
            user32.SetWindowLongPtrW.argtypes = [wintypes.HWND, ctypes.c_int, ctypes.c_void_p]
            user32.SetWindowLongPtrW.restype = ctypes.c_void_p
            shell32.DragQueryFileW.argtypes = [ctypes.c_void_p, wintypes.UINT, wintypes.LPWSTR, wintypes.UINT]
            shell32.DragQueryFileW.restype = wintypes.UINT
            shell32.DragFinish.argtypes = [ctypes.c_void_p]
            shell32.DragFinish.restype = None

            orig_proc = self._dnd_orig_wndproc

            def _wndproc(h: Any, msg: int, wp: int, lp: int) -> int:
                if msg == WM_DROPFILES:
                    hdrop = ctypes.c_void_p(wp)
                    count = shell32.DragQueryFileW(hdrop, 0xFFFFFFFF, None, 0)
                    dropped: list[Path] = []
                    for i in range(count):
                        nchars = shell32.DragQueryFileW(hdrop, i, None, 0) + 1
                        buf = ctypes.create_unicode_buffer(nchars)
                        shell32.DragQueryFileW(hdrop, i, buf, nchars)
                        if buf.value:
                            dropped.append(Path(buf.value))
                    shell32.DragFinish(hdrop)
                    if dropped:
                        self.after(0, lambda ps=dropped: self._add_paths(ps))
                    return 0
                return user32.CallWindowProcW(self._dnd_orig_wndproc, h, msg, wp, lp)

            self._dnd_proc = WNDPROC(_wndproc)
            self._dnd_hwnd = int(hwnd)
            self._dnd_orig_wndproc = user32.SetWindowLongPtrW(
                wintypes.HWND(hwnd), GWLP_WNDPROC, ctypes.cast(self._dnd_proc, ctypes.c_void_p)
            )
        except Exception:
            self._dnd_hwnd = None
            self._dnd_proc = None

    def _on_clean_change(self, _event: Any = None) -> None:
        key = CLEAN_LABEL_TO_KEY.get(self.clean_var.get(), "off")
        self.desc_var.set(CLEAN_DESCRIPTIONS.get(key, ""))

    def _on_close(self) -> None:
        if self._running:
            self._cancel()
        if os.name == "nt" and self._dnd_hwnd and self._dnd_orig_wndproc:
            try:
                import ctypes
                from ctypes import wintypes

                ctypes.windll.user32.SetWindowLongPtrW(
                    wintypes.HWND(self._dnd_hwnd), -4, self._dnd_orig_wndproc
                )
            except Exception:
                pass
            self._dnd_orig_wndproc = None
        self.destroy()

    def _add_paths(self, paths: Iterable[Path]) -> None:
        try:
            for p, root_dir in collect_audio_entries(paths):
                if p not in self.files:
                    self.files.append(p)
                    self.entries.append((p, root_dir))
                    if root_dir is not None:
                        try:
                            label = f"{root_dir.name}/{p.relative_to(root_dir)}"
                        except ValueError:
                            label = str(p)
                    else:
                        label = str(p)
                    self.listbox.insert("end", label)
        except Exception as exc:
            messagebox.showerror("Lỗi", str(exc))

    def _add_files(self) -> None:
        exts = " ".join(f"*{e}" for e in sorted(SUPPORTED_EXTENSIONS))
        names = filedialog.askopenfilenames(filetypes=(("Audio", exts), ("Tất cả tệp", "*.*")))
        if names:
            self._add_paths(Path(n) for n in names)

    def _add_folder(self) -> None:
        folder = filedialog.askdirectory()
        if folder:
            self._add_paths([Path(folder)])

    def _clear(self) -> None:
        if self._running:
            return
        self.entries.clear()
        self.files.clear()
        self.listbox.delete(0, "end")

    def _browse_out(self) -> None:
        folder = filedialog.askdirectory()
        if folder:
            self.output_var.set(folder)

    def _browse_ref(self) -> None:
        exts = " ".join(f"*{e}" for e in sorted(SUPPORTED_EXTENSIONS))
        name = filedialog.askopenfilename(filetypes=(("Audio", exts), ("Tất cả tệp", "*.*")))
        if name:
            self.ref_var.set(name)

    def _open_out_dir(self) -> None:
        raw = self.output_var.get().strip()
        target = Path(raw).expanduser().resolve() if raw else self._last_output_dir
        if not target and self.files:
            target = self.files[0].parent
        if target and target.exists():
            if os.name == "nt":
                os.startfile(str(target))  # type: ignore[attr-defined]
        else:
            messagebox.showinfo("Thông tin", "Chưa có thư mục kết quả hợp lệ.")

    def _cancel(self) -> None:
        self._cancel_event.set()
        self.status_var.set("Đang hủy tiến trình FFmpeg...")
        with self._proc_lock:
            for proc in list(self._active_procs):
                _kill_process_tree(proc)

    def _collect_gui_settings(self) -> tuple[Path | None, int | None, bool, str, bool, str, bool, bool, bool, int, Path | None, bool]:
        """Collect current GUI encoding, cleanup, output, and reference settings."""
        rate_str = self.rate_var.get()
        rate = None if rate_str == "Giữ nguyên" else int(rate_str.split()[0])
        clean = CLEAN_LABEL_TO_KEY.get(self.clean_var.get(), "off")
        fmt = FORMAT_LABEL_TO_KEY.get(self.format_var.get(), "flac16")
        out_dir = Path(self.output_var.get().strip()) if self.output_var.get().strip() else None
        ref_path = Path(self.ref_var.get().strip()) if self.ref_var.get().strip() else None
        return (
            out_dir,
            rate,
            self.overwrite_var.get(),
            clean,
            self.normalize_var.get(),
            fmt,
            self.keep_tree_var.get(),
            self.resume_var.get(),
            self.export_stems_var.get(),
            2 if self.ai_shifts_var.get() else 1,
            ref_path,
            self.package_rar_var.get(),
        )

    def _get_yt_raw(self) -> str:
        return self.yt_text.get("1.0", "end-1c")

    def _update_yt_count(self, _event: Any = None) -> None:
        import yt_download

        valid, invalid = yt_download.parse_youtube_urls(self._get_yt_raw())
        if invalid:
            self.yt_count_var.set(f"{len(valid)} link ({len(invalid)} lỗi)")
        else:
            self.yt_count_var.set(f"{len(valid)} link")

    def _clear_yt(self) -> None:
        if self._running:
            return
        self.yt_text.delete("1.0", "end")
        self.yt_count_var.set("0 link")

    def _load_yt_file(self) -> None:
        if self._running:
            return
        name = filedialog.askopenfilename(filetypes=(("Text files", "*.txt"), ("Tất cả tệp", "*.*")))
        if not name:
            return
        import yt_download

        valid, invalid = yt_download.load_youtube_urls_from_file(Path(name))
        if not valid and not invalid:
            messagebox.showinfo("Thông tin", "Tệp không có link YouTube nào.")
            return
        cur, _ = yt_download.parse_youtube_urls(self._get_yt_raw())
        merged = list(dict.fromkeys([*cur, *valid]))
        self.yt_text.delete("1.0", "end")
        if merged:
            self.yt_text.insert("1.0", "\n".join(merged))
        self._update_yt_count()

    def _start(self) -> None:
        if self._running:
            return
        raw_yt = self._get_yt_raw().strip()
        if not self.files and not raw_yt:
            messagebox.showinfo("Thông tin", "Hãy thêm tệp âm thanh hoặc dán link YouTube trước.")
            return

        yt_urls: list[str] = []
        yt_invalid: list[str] = []
        if raw_yt:
            import yt_download

            yt_urls, yt_invalid = yt_download.parse_youtube_urls(raw_yt)
            if not yt_urls and not self.files:
                messagebox.showerror(
                    "Lỗi",
                    "Không tìm thấy link YouTube hợp lệ nào (hỗ trợ youtube.com, music.youtube.com, youtu.be).",
                )
                return

        (
            out_dir, rate, overwrite, clean, normalize, fmt,
            keep_tree, resume, export_stems, ai_shifts, ref_path, package_rar,
        ) = self._collect_gui_settings()

        self._cancel_event.clear()
        self._running = True
        self.start_btn.configure(state="disabled")
        self.yt_load_btn.configure(state="disabled")
        self.cancel_btn.configure(state="normal")

        if not self.files:
            target_dir = out_dir.expanduser().resolve() if out_dir is not None else (Path.home() / "Downloads" / "AudioUpsampler_YT")
            self.bar.configure(maximum=len(yt_urls) * 100, value=0)
            skip_note = f" (bỏ qua {len(yt_invalid)} dòng lỗi)" if yt_invalid else ""
            self.status_var.set(f"Đang xử lý {len(yt_urls)} link YouTube{skip_note}...")
            threading.Thread(
                target=self._youtube_worker,
                args=(yt_urls, yt_invalid, target_dir, rate, overwrite, clean, normalize, fmt, resume, export_stems, ai_shifts, ref_path, package_rar),
                daemon=True,
            ).start()
            return

        yt_after = (yt_urls, yt_invalid) if yt_urls else None
        self.bar.configure(maximum=len(self.files) * 100, value=0)
        self.status_var.set(f"Đang phân tích & chuẩn bị {len(self.files)} tệp...")
        threading.Thread(
            target=self._worker,
            args=(
                list(self.entries), out_dir, rate, overwrite, clean,
                normalize, fmt, keep_tree, resume, export_stems, ai_shifts, ref_path, package_rar, yt_after,
            ),
            daemon=True,
        ).start()

    def _youtube_worker(
        self,
        urls: list[str],
        invalid_lines: list[str],
        target_dir: Path,
        rate: int | None,
        overwrite: bool,
        clean: str,
        normalize: bool,
        fmt: str,
        resume: bool,
        export_stems: bool,
        ai_shifts: int,
        ref_path: Path | None,
        package_rar: bool,
        local_summary: str | None = None,
    ) -> None:
        import yt_download

        ok, skip, dl_count = 0, 0, 0
        ok_lines: list[str] = []
        skip_lines: list[str] = [f"LINK KHÔNG HỢP LỆ: {x}" for x in invalid_lines]
        err: list[str] = []
        failed_urls: list[str] = []
        total_urls = len(urls)
        t0 = time.monotonic()

        yt_tmp_ctx = tempfile.TemporaryDirectory(prefix="yt_dl_") if package_rar else None
        dl_dir = Path(yt_tmp_ctx.name) if yt_tmp_ctx is not None else target_dir
        prefetch_ex = ThreadPoolExecutor(max_workers=1) if total_urls >= 2 else None
        next_dl_fut: Any = None
        try:
            for u_idx, url in enumerate(urls):
                if self._cancel_event.is_set():
                    if next_dl_fut is not None:
                        try:
                            next_dl_fut.result()
                        except Exception:
                            pass
                        next_dl_fut = None
                    skip += 1
                    skip_lines.append(f"HỦY: {url}")
                    continue

                base_val = u_idx * 100.0

                def _eta_suffix(overall: float) -> str:
                    frac = overall / (total_urls * 100.0)
                    if frac < 0.02:
                        return ""
                    elapsed = time.monotonic() - t0
                    return f" | còn {_format_eta(elapsed * (1.0 - frac) / frac)}"

                def on_dl(pct: float, stage: str, idx: int = u_idx, bv: float = base_val) -> None:
                    overall = bv + min(30.0, pct * 0.30)
                    eta = _eta_suffix(overall)
                    self.after(0, lambda v=overall: self.bar.configure(value=v))
                    self.after(
                        0,
                        lambda m=f"[{idx + 1}/{total_urls}] Đang {stage} — {pct:.0f}%{eta}": self.status_var.set(m),
                    )

                try:
                    if next_dl_fut is not None:
                        downloaded = next_dl_fut.result()
                        next_dl_fut = None
                    else:
                        downloaded = yt_download.download_youtube_mp3(
                            url,
                            dl_dir,
                            progress_cb=on_dl,
                            cancel_event=self._cancel_event,
                            proc_registry=self._active_procs,
                            proc_lock=self._proc_lock,
                        )
                    if (
                        prefetch_ex is not None
                        and u_idx + 1 < total_urls
                        and not self._cancel_event.is_set()
                    ):
                        next_dl_fut = prefetch_ex.submit(
                            yt_download.download_youtube_mp3,
                            urls[u_idx + 1],
                            dl_dir,
                            progress_cb=None,
                            cancel_event=self._cancel_event,
                            proc_registry=self._active_procs,
                            proc_lock=self._proc_lock,
                        )
                    dl_count += len(downloaded)
                    self._last_output_dir = target_dir
                    if not package_rar:
                        self.after(0, lambda ps=list(downloaded): self._add_paths(ps))
                    n_dl = len(downloaded)
                    for m_idx, mp3_path in enumerate(downloaded):
                        if self._cancel_event.is_set():
                            raise InterruptedError("Đã hủy.")

                        def on_up(
                            pct: float,
                            speed: str,
                            uidx: int = u_idx,
                            bv: float = base_val,
                            mi: int = m_idx,
                            ntot: int = n_dl,
                            name: str = mp3_path.name,
                        ) -> None:
                            overall = bv + 30.0 + ((mi + pct / 100.0) / ntot) * 70.0
                            sp = f" ({speed})" if speed else ""
                            eta = _eta_suffix(overall)
                            self.after(0, lambda v=overall: self.bar.configure(value=v))
                            self.after(
                                0,
                                lambda m=f"[{uidx + 1}/{total_urls}] Upsample {name} — {pct:.0f}%{sp}{eta}": self.status_var.set(m),
                            )

                        notes: list[str] = []
                        dest = upsample_to_flac(
                            mp3_path, target_dir, rate, overwrite, clean, normalize, notes, fmt,
                            cancel_event=self._cancel_event,
                            proc_registry=self._active_procs,
                            proc_lock=self._proc_lock,
                            progress_cb=on_up,
                            skip_existing=resume,
                            export_stems=export_stems,
                            ai_shifts=ai_shifts,
                            reference=ref_path,
                            package_rar=package_rar,
                        )
                        if dest is None:
                            skip += 1
                            skip_lines.append(f"BỎ QUA: {mp3_path.name}")
                        else:
                            ok += 1
                            sz_mb = dest.stat().st_size / 1048576
                            ok_lines.append(f"OK: {mp3_path.name} -> {dest} ({sz_mb:.2f} MB)")
                except InterruptedError:
                    skip += 1
                    skip_lines.append(f"HỦY: {url}")
                except Exception as exc:
                    err.append(f"{url}: {exc}")
                    failed_urls.append(url)
                self.after(0, lambda v=(u_idx + 1) * 100.0: self.bar.configure(value=v))
        finally:
            if prefetch_ex is not None:
                prefetch_ex.shutdown(wait=True)
            if yt_tmp_ctx is not None:
                yt_tmp_ctx.cleanup()

        elapsed = time.monotonic() - t0
        summary = (
            f"{'Đã hủy. ' if self._cancel_event.is_set() else ''}"
            f"Xong trong {elapsed:.1f}s ({total_urls} link): tải {dl_count} MP3, upsample {ok} thành công, {skip} bỏ qua, {len(err)} lỗi."
        )
        if total_urls >= 2 and target_dir.exists():
            rpt = _write_batch_report(target_dir, summary, ok_lines, skip_lines, err)
            summary += f"\nBáo cáo: {rpt}"
        detail = summary
        if ok_lines:
            detail += "\n\n" + "\n".join(ok_lines[:6])
        if err:
            detail += "\n\nLỗi:\n" + "\n".join(err[:6])

        if local_summary:
            detail = f"Tệp cục bộ:\n{local_summary}\n\nYouTube:\n{detail}"
        dialog_title = "Kết quả" if local_summary else "Kết quả YouTube"

        def finish_yt() -> None:
            self._running = False
            self.status_var.set(summary)
            self.start_btn.configure(state="normal")
            self.yt_load_btn.configure(state="normal")
            self.cancel_btn.configure(state="disabled")
            if not failed_urls and ok > 0:
                self.yt_text.delete("1.0", "end")
            elif failed_urls:
                self.yt_text.delete("1.0", "end")
                self.yt_text.insert("1.0", "\n".join(failed_urls))
            self._update_yt_count()
            messagebox.showinfo(dialog_title, detail)

        self.after(0, finish_yt)

    def _worker(
        self,
        entries: list[tuple[Path, Path | None]],
        out_dir: Path | None,
        rate: int | None,
        overwrite: bool,
        clean: str,
        normalize: bool,
        fmt: str,
        keep_tree: bool,
        resume: bool,
        export_stems: bool,
        ai_shifts: int,
        ref_path: Path | None,
        package_rar: bool,
        yt_after: tuple[list[str], list[str]] | None = None,
    ) -> None:
        ok, skip, total_bytes = 0, 0, 0
        ok_lines: list[str] = []
        skip_lines: list[str] = []
        err: list[str] = []
        total = len(entries)
        batch_start = time.monotonic()
        progress_map: dict[int, float] = {i: 0.0 for i in range(total)}
        prog_lock = threading.Lock()
        last_ui = [0.0]

        def run_one(idx: int, src: Path, root_dir: Path | None) -> tuple[Path | None, list[str]]:
            def on_prog(pct: float, speed: str) -> None:
                with prog_lock:
                    progress_map[idx] = pct
                    overall = sum(progress_map.values())
                now = time.monotonic()
                if now - last_ui[0] >= 0.2:
                    last_ui[0] = now
                    sp = f" ({speed})" if speed else ""
                    frac = overall / (total * 100.0)
                    eta_str = ""
                    if frac >= 0.02:
                        elapsed = now - batch_start
                        eta_sec = elapsed * (1.0 - frac) / frac
                        eta_str = f" | còn {_format_eta(eta_sec)}"
                    self.after(0, lambda v=overall: self.bar.configure(value=v))
                    self.after(
                        0,
                        lambda m=f"Đang xử lý [{idx + 1}/{total}] {src.name} — {pct:.0f}%{sp}{eta_str}": self.status_var.set(m),
                    )

            target_out = _resolve_batch_output_dir(src, root_dir, out_dir, keep_tree)
            notes: list[str] = []
            dest = upsample_to_flac(
                src, target_out, rate, overwrite, clean, normalize, notes, fmt,
                cancel_event=self._cancel_event,
                proc_registry=self._active_procs,
                proc_lock=self._proc_lock,
                progress_cb=on_prog,
                skip_existing=resume,
                export_stems=export_stems,
                ai_shifts=ai_shifts,
                reference=ref_path,
                package_rar=package_rar,
            )
            return dest, notes

        with ThreadPoolExecutor(max_workers=_batch_max_workers(clean)) as pool:
            futs = {pool.submit(run_one, i, p, root): (i, p) for i, (p, root) in enumerate(entries)}
            for fut in as_completed(futs):
                idx, src = futs[fut]
                try:
                    dest, notes = fut.result()
                    if dest is None:
                        skip += 1
                        skip_lines.append(f"BỎ QUA: {src}")
                    else:
                        ok += 1
                        sz = dest.stat().st_size
                        total_bytes += sz
                        self._last_output_dir = dest.parent
                        note_s = f" | {notes[0]}" if notes else ""
                        ok_lines.append(f"OK: {src.name} -> {dest} ({sz / 1048576:.2f} MB{note_s})")
                except InterruptedError:
                    skip += 1
                    skip_lines.append(f"HỦY: {src}")
                except Exception as exc:
                    err.append(f"{src.name}: {exc}")
                with prog_lock:
                    progress_map[idx] = 100.0
                    overall = sum(progress_map.values())
                self.after(0, lambda v=overall: self.bar.configure(value=v))

        total_mb = total_bytes / (1024 * 1024)
        total_sec = time.monotonic() - batch_start
        prefix = "Đã hủy. " if self._cancel_event.is_set() else ""
        summary = f"{prefix}Hoàn tất trong {total_sec:.1f}s: {ok} thành công ({total_mb:.1f} MB), {skip} bỏ qua, {len(err)} lỗi."
        report_dir = out_dir or self._last_output_dir
        if total >= 2 and report_dir is not None and report_dir.exists():
            rpt = _write_batch_report(report_dir, summary, ok_lines, skip_lines, err)
            summary += f"\nBáo cáo: {rpt}"
        if yt_after is not None and not self._cancel_event.is_set():
            yt_urls, yt_invalid = yt_after
            target_dir = out_dir.expanduser().resolve() if out_dir is not None else (Path.home() / "Downloads" / "AudioUpsampler_YT")
            self.after(0, lambda n=len(yt_urls): self.bar.configure(maximum=n * 100, value=0))
            skip_note = f" (bỏ qua {len(yt_invalid)} dòng lỗi)" if yt_invalid else ""
            self.after(
                0,
                lambda m=f"Đang xử lý {len(yt_urls)} link YouTube{skip_note}...": self.status_var.set(m),
            )
            self._youtube_worker(
                yt_urls, yt_invalid, target_dir, rate, overwrite, clean,
                normalize, fmt, resume, export_stems, ai_shifts, ref_path, package_rar,
                local_summary=summary,
            )
            return

        detail = summary if not err else summary + "\n\n" + "\n".join(err[:6])

        def finish() -> None:
            self._running = False
            self.status_var.set(summary)
            self.start_btn.configure(state="normal")
            self.yt_load_btn.configure(state="normal")
            self.cancel_btn.configure(state="disabled")
            messagebox.showinfo("Kết quả", detail)

        self.after(0, finish)


def main() -> int:
    parser = argparse.ArgumentParser(description="Upsample, phục chế AI và chuẩn hóa âm thanh gọn nhẹ.")
    parser.add_argument("inputs", nargs="*", type=str, help="Tệp, thư mục nguồn hoặc link YouTube (bỏ trống để mở GUI)")
    parser.add_argument("--youtube", action="append", default=None, help="Link YouTube cần tải MP3 (kèm ảnh bìa) rồi tự upsample")
    parser.add_argument("--youtube-file", type=Path, help="Tệp .txt chứa danh sách link YouTube (mỗi dòng 1 link)")
    parser.add_argument(
        "--format",
        dest="output_format",
        choices=tuple(OUTPUT_FORMATS.keys()),
        default="flac16",
        help="Định dạng đầu ra (mặc định: flac16 nhẹ ~45%% so với 24-bit)",
    )
    parser.add_argument("--rate", type=int, default=48000, help="Sample rate đích (mặc định: 48000, 0 = giữ nguyên)")
    parser.add_argument(
        "--clean",
        choices=tuple(CLEAN_PRESETS.keys()),
        default="off",
        help="Chế độ xử lý (off/auto/master_ai/stem_hq/stem_pro/stem_demucs/restore_pro/dereverb/ai/deep/ai_novasr/ai_apbwe/ai_apollo/ai_sr/dj/master/music/enhance/hiss/voice/vinyl)",
    )
    parser.add_argument("--normalize", action="store_true", help="Chuẩn hóa âm lượng tuyến tính (-14 LUFS)")
    parser.add_argument("-o", "--output-dir", type=Path, help="Thư mục xuất (mặc định cạnh tệp nguồn)")
    parser.add_argument("--overwrite", action="store_true", help="Ghi đè tệp đích nếu đã tồn tại")
    parser.add_argument(
        "--keep-tree",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Giữ cấu trúc thư mục con khi xuất hàng loạt (mặc định: bật)",
    )
    parser.add_argument("--resume", action="store_true", help="Bỏ qua tệp đầu ra đã tồn tại (Resume)")
    parser.add_argument("--export-stems", action="store_true", help="Lưu riêng các lớp AI (chỉ dùng với master_ai/stem_hq/stem_pro/stem_demucs)")
    parser.add_argument(
        "--ai-shifts",
        type=int,
        choices=(1, 2),
        default=1,
        help="Số lượt dịch pha AI (2 = siêu nét, khử vết nối chunk, chậm gấp đôi)",
    )
    parser.add_argument("--report", action="store_true", help="Xuất báo cáo batch_report.txt")
    parser.add_argument("--reference", type=Path, help="Tệp nhạc mẫu chuẩn để khớp phổ EQ & không gian (MatchRef)")
    parser.add_argument(
        "--package-rar",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Đóng gói đầu ra thành tệp .rar (<Tên bài> - <Ca sĩ chính>.rar chứa Nhạc + Lyric + Cover, mặc định: bật)",
    )
    parser.add_argument("--gui", action="store_true", help="Mở giao diện đồ họa")
    args = parser.parse_args()

    if args.gui or (not args.inputs and not args.youtube and not args.youtube_file):
        UpsampleApp().mainloop()
        return 0

    import yt_download

    yt_urls: list[str] = []
    if args.youtube:
        parsed_yt, _ = yt_download.parse_youtube_urls("\n".join(args.youtube))
        yt_urls.extend(parsed_yt)
    if args.youtube_file:
        try:
            file_yt, _ = yt_download.load_youtube_urls_from_file(args.youtube_file.expanduser().resolve())
            yt_urls.extend(file_yt)
        except OSError as exc:
            parser.exit(1, f"Lỗi đọc tệp YouTube: {exc}\n")

    local_inputs: list[Path] = []
    for raw_in in args.inputs:
        if yt_download.is_youtube_url(raw_in):
            yt_urls.append(raw_in)
        else:
            local_inputs.append(Path(raw_in))
    yt_urls = list(dict.fromkeys(yt_urls))

    entries: list[tuple[Path, Path | None]] = []
    if local_inputs:
        try:
            entries.extend(collect_audio_entries(local_inputs))
        except (FileNotFoundError, ValueError, OSError) as exc:
            parser.exit(1, f"Lỗi: {exc}\n")

    ok, skip, err = 0, 0, 0
    ok_lines: list[str] = []
    skip_lines: list[str] = []
    err_lines: list[str] = []

    yt_entries: set[Path] = set()
    yt_tmp_ctx = tempfile.TemporaryDirectory(prefix="yt_dl_") if (yt_urls and args.package_rar) else None
    yt_out_dir = args.output_dir.expanduser().resolve() if args.output_dir is not None else (Path.home() / "Downloads" / "AudioUpsampler_YT")
    yt_dl_dir = Path(yt_tmp_ctx.name) if yt_tmp_ctx is not None else yt_out_dir

    try:
        if yt_urls:
            for idx, url in enumerate(yt_urls, 1):
                try:
                    dl_paths = yt_download.download_youtube_mp3(url, yt_dl_dir)
                    for mp3 in dl_paths:
                        print(f"ĐÃ TẢI MP3 [{idx}/{len(yt_urls)}] [{mp3.name}] -> {mp3}")
                        entries.append((mp3, None))
                        yt_entries.add(mp3)
                except Exception as exc:
                    err += 1
                    err_lines.append(f"{url}: {exc}")
                    print(f"LỖI TẢI [{idx}/{len(yt_urls)}] [{url}]: {exc}", file=sys.stderr)

        if not entries and not err:
            parser.exit(1, "Lỗi: Không tìm thấy tệp âm thanh hợp lệ.\n")
        with ThreadPoolExecutor(max_workers=_batch_max_workers(args.clean)) as pool:
            def run_one(p: Path, root_dir: Path | None) -> tuple[Path | None, list[str]]:
                notes: list[str] = []
                target_out = yt_out_dir if p in yt_entries else _resolve_batch_output_dir(p, root_dir, args.output_dir, args.keep_tree)
                dest = upsample_to_flac(
                    p,
                    target_out,
                    args.rate,
                    args.overwrite,
                    args.clean,
                    args.normalize,
                    notes,
                    args.output_format,
                    skip_existing=args.resume,
                    export_stems=args.export_stems,
                    ai_shifts=args.ai_shifts,
                    reference=args.reference,
                    package_rar=args.package_rar,
                )
                return dest, notes

            futs = {pool.submit(run_one, p, root): p for p, root in entries}
            for fut in as_completed(futs):
                src = futs[fut]
                try:
                    dest, notes = fut.result()
                    if dest is None:
                        skip += 1
                        skip_lines.append(f"BỎ QUA: {src}")
                        print(f"BỎ QUA [{src.name}]: đã tồn tại hoặc không cần xử lý")
                    else:
                        ok += 1
                        size_mb = dest.stat().st_size / (1024 * 1024)
                        suffix = f" | {notes[0]}" if notes else ""
                        ok_lines.append(f"OK: {src.name} -> {dest} ({size_mb:.2f} MB{suffix})")
                        print(f"OK [{src.name}] -> {dest} ({size_mb:.2f} MB{suffix})")
                except Exception as exc:
                    err += 1
                    err_lines.append(f"{src}: {exc}")
                    print(f"LỖI [{src}]: {exc}", file=sys.stderr)
    finally:
        if yt_tmp_ctx is not None:
            yt_tmp_ctx.cleanup()

    summary = f"Hoàn tất: {ok} thành công, {skip} bỏ qua, {err} lỗi."
    print(summary)
    if (args.report or len(entries) >= 2) and args.output_dir is not None:
        rpt = _write_batch_report(
            args.output_dir.expanduser().resolve(), summary, ok_lines, skip_lines, err_lines
        )
        print(f"Báo cáo: {rpt}")
    return 1 if err else 0


if __name__ == "__main__":
    raise SystemExit(main())
