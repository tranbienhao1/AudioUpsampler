"""Core audio upsampling, AI restoration, adaptive mastering, and batch pipeline."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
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
from typing import Any, Callable, Iterable

_CORE_DIR = str(Path(__file__).resolve().parent)
_ROOT_DIR = Path(__file__).resolve().parent.parent
if _CORE_DIR not in sys.path:
    sys.path.insert(0, _CORE_DIR)

import numpy as np

from audio_metrics import (
    _extract_lr_rms,
    _extract_stat,
    _split_astats_blocks,
    _stream_whole_file_ph_and_psd,
    analyze_signal,
    compute_dr14,
    detect_effective_bit_depth,
    format_audio_inspection,
    inspect_audio,
    verify_flac_integrity,
)

_SUBPROCESS_FLAGS = getattr(subprocess, "CREATE_NO_WINDOW", 0) if os.name == "nt" else 0

SUPPORTED_EXTENSIONS: frozenset[str] = frozenset({
    ".mp3", ".wav", ".flac", ".m4a", ".aac", ".ogg",
    ".opus", ".webm", ".wma", ".aiff", ".aif", ".alac",
})

_SETTINGS_PATH = (_ROOT_DIR / "upsample_settings.json")

OUTPUT_FORMATS: dict[str, dict[str, str]] = {
    "flac16": {"ext": "flac", "label": "FLAC 16-bit (Nhẹ ~45%)"},
    "flac24": {"ext": "flac", "label": "FLAC 24-bit (Hi-Res)"},
    "alac": {"ext": "m4a", "label": "ALAC Lossless (Apple M4A)"},
    "wav24": {"ext": "wav", "label": "WAV 24-bit (Studio/DJ)"},
    "m4a": {"ext": "m4a", "label": "AAC 256k (Rất gọn)"},
    "opus": {"ext": "opus", "label": "Opus 192k (Siêu gọn)"},
}

LUFS_PRESETS: dict[str, float] = {
    "Tự động (Theo thể loại)": 0.0,
    "-14 LUFS (YouTube/Spotify)": -14.0,
    "-16 LUFS (Apple Music)": -16.0,
    "-11 LUFS (Club/DJ)": -11.0,
    "-18 LUFS (Hi-Fi/RG)": -18.0,
}
FORMAT_LABEL_TO_KEY: dict[str, str] = {v["label"]: k for k, v in OUTPUT_FORMATS.items()}

RNNOISE_MODEL_PATH = (_ROOT_DIR / "models") / "rnnoise.rnnn"

POST_LIMITER_FILTER = "alimiter=limit=0.8913:level=disabled"


def _build_true_peak_limiter(
    final_rate: int,
    output_format: str,
    use_soxr: bool,
    *,
    ultra_smooth: bool = False,
) -> str:
    """4x-oversampled True Peak limiter guaranteeing <= -1.0 dBTP without inter-sample clipping."""
    os_rate = min(384000, max(176400, final_rate * 4))
    if ultra_smooth:
        import smart_denoise_max

        up = smart_denoise_max.build_ultra_smooth_resample_filter(
            os_rate, "flac24", use_soxr, ultra_smooth=True
        )
        down = smart_denoise_max.build_ultra_smooth_resample_filter(
            final_rate, output_format, use_soxr, ultra_smooth=True
        )
        return (
            f"{up},"
            "alimiter=limit=0.832:attack=2.0:release=85:level=disabled,"
            f"{down}"
        )
    res_opt = "resampler=soxr:precision=28" if use_soxr else "resampler=swr:filter_size=64:phase_shift=10:cutoff=0.98"
    down = f"aresample={final_rate}:{res_opt}"
    if output_format == "flac16":
        dither = "shibata" if final_rate in (44100, 48000) else "triangular_hp"
        down += f":osf=s16:dither_method={dither}"
    return (
        f"aresample={os_rate}:{res_opt},"
        "alimiter=limit=0.832:attack=1.5:release=65:level=disabled,"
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
    "transparent": "",
    "auto": "",
    "master_ai": "",
    "stem_hq": "",
    "stem_roformer": "",
    "stem_pro": "",
    "stem_demucs": "",
    "musical_4stem": "",
    "restore_pro": "",
    "ultra_clean": "",
    "dereverb": "",
    "ai": "",
    "deep": "",
    "ai_novasr": "",
    "ai_apbwe": "",
    "ai_apollo": "",
    "ai_sr": "",
    "dj": (
        "highpass=f=26:poles=2,afftdn=nr=10:nf=-32:tn=1,"
        "equalizer=f=260:t=q:w=1.3:g=-1.2,"
        "equalizer=f=3600:t=q:w=2.0:g=-1.2,"
        "treble=g=1.2:f=11500:t=q:w=0.7"
    ),
    "master": (
        "highpass=f=25:poles=2,afftdn=nr=10:nf=-34:tn=1,"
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
    "Master trong suốt (chỉ sửa lỗi đo được)": "transparent",
    "Tự động (Thông minh)": "auto",
    "AI Master Toàn Diện (Ensemble + DeReverb + DFNet3 + NovaSR 23k)": "master_ai",
    "Tách AI Kép Ensemble (KimVocal2 + Voc_FT + DFNet3)": "stem_hq",
    "Tách AI SOTA Mel-Band RoFormer (Siêu sạch)": "stem_roformer",
    "Tách AI Vocal + Beat (Xử lý riêng từng lớp)": "stem_pro",
    "Tách AI 4 lớp Demucs v4 (Vocal/Drums/Bass/Other)": "stem_demucs",
    "AI Master 4 lớp Demucs v4 (Trống sắc + Đàn rộng + Vocal ấm)": "musical_4stem",
    "Phục chế toàn diện (DeepFilterNet3 48k + Bass Mono)": "restore_pro",
    "Siêu sạch & Mượt tối đa (DFNet3 48k + DeHum + Multi-Stage)": "ultra_clean",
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
    "transparent": "Master trong suốt: chỉ sửa DC, ngược pha, ù điện, lệch kênh và clipping đo được; giữ nguyên EQ, stereo và độ động.",
    "auto": "Thông minh & Nhạc tính tự động: tự sửa lỗi, tái tạo chi tiết AP-BWE (<=15p) / NovaSR (DJ set) + tăng độ nét vi chi tiết, độ ấm analog & không gian phòng thu.",
    "master_ai": "Chế độ AI mạnh nhất: Tách kép (Kim2+VocFT) -> Khử vang & DFNet3 48k cho Vocal -> MonoBass Beat -> Tái tạo 23kHz bằng NovaSR.",
    "stem_hq": "Tách Vocal/Beat bằng 2 mô hình AI song song (Kim_Vocal_2 + Voc_FT), khử vang nhẹ + lọc DeepFilterNet3 48kHz trên Vocal, giữ nguyên Beat sạch.",
    "stem_roformer": "Dùng AI SOTA Mel-Band RoFormer Student (208 MB) tách Vocal/Beat siêu sạch ít lọt hi-hat + lọc DeepFilterNet3 48kHz cho Vocal.",
    "stem_pro": "Dùng AI Kim_Vocal_2 tách riêng Vocal (lọc FFT mạnh + Gate + De-Esser) & Beat (cắt đục 220Hz + FFT) rồi trộn lại.",
    "stem_demucs": "Dùng AI Demucs v4 tách riêng 4 lớp (Vocal / Drums / Bass Mono / Nhạc cụ) để xử lý độc lập rồi trộn lại.",
    "musical_4stem": "AI Master 4 lớp Demucs v4: Trống & Bass giữ khô 100% + tăng độ nảy trống, Đàn/Synth rộng 3D + Room IR, Vocal ấm + Plate IR + AP-BWE/NovaSR.",
    "restore_pro": "Chuỗi toàn diện: De-Reverb AI + DeepFilterNet3 AI 48kHz + Cắt lặng + Bass Mono.",
    "ultra_clean": "Giảm nhiễu tối đa & mượt tuyệt đối: phân tích nền nhiễu -> AI DeepFilterNet3 48kHz -> DeHum 50/60Hz -> lọc đa tầng mềm mượt không bơm nền.",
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

QUICK_PRESETS: dict[str, dict[str, Any]] = {
    "smart_auto": {
        "title": "Tự động Toàn diện",
        "clean": "auto",
        "rate": "Tự động (Tối ưu)",
        "format": "flac16",
        "normalize": True,
        "lufs": "Tự động (Theo thể loại)",
        "package_rar": False,
        "trim_silence": True,
        "sponsorblock": False,
        "split_chapters": False,
        "qa": True,
        "album_rg": False,
        "ai_shifts": False,
        "keep_tree": True,
        "resume": True,
        "smart_organize": True,
        "smart_sort": True,
        "auto_cover": True,
        "auto_bpm_key": False,
        "companion_format": "Tắt",
        "archive_originals": False,
        "auto_rules": True,
        "auto_lyrics": False,
        "smart_retry": True,
        "auto_quarantine": False,
        "auto_manifest": True,
        "auto_fade": True,
        "fix_tags": True,
        "export_previews": False,
        "auto_chapters": False,
        "auto_stereo_fix": True,
        "auto_mood_tag": True,
        "podcast_polish": False,
        "auto_dehum": False,
        "auto_declip": True,
        "auto_monobass": False,
        "analog_warmth": "",
        "ultra_smooth": True,
        "name_template": "",
        "desc": "Chuẩn 1-Click thông minh: Auto AI + Rules + DeClip + StereoFix + Auto-LUFS + lọc tên/bìa HD + Auto-QA & Manifest.",
    },
    "yt_single": {
        "title": "YouTube / Nhạc lẻ",
        "clean": "auto",
        "rate": "Tự động (Tối ưu)",
        "format": "flac16",
        "normalize": True,
        "lufs": "Tự động (Theo thể loại)",
        "package_rar": True,
        "trim_silence": True,
        "sponsorblock": True,
        "split_chapters": False,
        "qa": True,
        "album_rg": False,
        "ai_shifts": False,
        "keep_tree": True,
        "resume": True,
        "smart_organize": True,
        "smart_sort": True,
        "auto_cover": True,
        "auto_bpm_key": False,
        "companion_format": "Tắt",
        "archive_originals": False,
        "auto_rules": False,
        "auto_lyrics": True,
        "smart_retry": True,
        "auto_quarantine": False,
        "auto_manifest": False,
        "auto_fade": True,
        "fix_tags": True,
        "export_previews": False,
        "auto_chapters": False,
        "auto_stereo_fix": True,
        "auto_mood_tag": True,
        "podcast_polish": False,
        "auto_dehum": False,
        "auto_declip": True,
        "auto_monobass": False,
        "analog_warmth": "",
        "ultra_smooth": False,
        "name_template": "",
        "desc": "Tối ưu YouTube/nhạc lẻ: SponsorBlock + Auto AI + DeClip + StereoFix + bìa 4K + Lyric LRCLIB & .RAR + Auto-QA.",
    },
    "dj_mixset": {
        "title": "DJ Set / Club",
        "clean": "auto",
        "rate": "48000 Hz",
        "format": "flac16",
        "normalize": True,
        "lufs": "-11 LUFS (Club/DJ)",
        "package_rar": False,
        "trim_silence": False,
        "sponsorblock": False,
        "split_chapters": True,
        "qa": True,
        "album_rg": False,
        "ai_shifts": False,
        "keep_tree": True,
        "resume": True,
        "smart_organize": False,
        "smart_sort": False,
        "auto_cover": False,
        "auto_bpm_key": True,
        "companion_format": "Tắt",
        "archive_originals": False,
        "auto_rules": False,
        "auto_lyrics": False,
        "smart_retry": True,
        "auto_quarantine": False,
        "auto_manifest": True,
        "auto_fade": True,
        "fix_tags": True,
        "export_previews": False,
        "auto_chapters": True,
        "auto_stereo_fix": True,
        "auto_mood_tag": True,
        "podcast_polish": False,
        "auto_dehum": False,
        "auto_declip": True,
        "auto_monobass": True,
        "analog_warmth": "",
        "ultra_smooth": False,
        "name_template": "",
        "desc": "Chuyên DJ Set/Club: -11 LUFS, MonoBass <120Hz chống triệt pha, BPM/Camelot Key, Chapter .CUE & Manifest.",
    },
    "mp3_restore": {
        "title": "Phục chế MP3 / Fake",
        "clean": "ai_apollo",
        "rate": "Tự động (Tối ưu)",
        "format": "flac24",
        "normalize": True,
        "lufs": "Tự động (Theo thể loại)",
        "package_rar": False,
        "trim_silence": True,
        "sponsorblock": False,
        "split_chapters": False,
        "qa": True,
        "album_rg": False,
        "ai_shifts": True,
        "keep_tree": True,
        "resume": True,
        "smart_organize": True,
        "smart_sort": True,
        "auto_cover": True,
        "auto_bpm_key": False,
        "companion_format": "Tắt",
        "archive_originals": False,
        "auto_rules": False,
        "auto_lyrics": False,
        "smart_retry": True,
        "auto_quarantine": False,
        "auto_manifest": True,
        "auto_fade": True,
        "fix_tags": True,
        "export_previews": False,
        "auto_chapters": False,
        "auto_stereo_fix": True,
        "auto_mood_tag": True,
        "podcast_polish": False,
        "auto_dehum": True,
        "auto_declip": True,
        "auto_monobass": False,
        "analog_warmth": "subtle",
        "ultra_smooth": True,
        "name_template": "",
        "desc": "Phục hồi MP3 nén/Fake Lossless: Apollo + 2x Shift + DeClip + DeHum + Warmth nhẹ, xuất FLAC 24-bit & Auto-QA.",
    },
    "master_studio": {
        "title": "Master AI Phòng Thu",
        "clean": "master_ai",
        "rate": "48000 Hz",
        "format": "flac24",
        "normalize": True,
        "lufs": "-14 LUFS (YouTube/Spotify)",
        "package_rar": False,
        "trim_silence": True,
        "sponsorblock": False,
        "split_chapters": False,
        "qa": True,
        "album_rg": False,
        "ai_shifts": True,
        "keep_tree": True,
        "resume": True,
        "smart_organize": False,
        "smart_sort": True,
        "auto_cover": False,
        "auto_bpm_key": False,
        "companion_format": "Tắt",
        "archive_originals": False,
        "auto_rules": False,
        "auto_lyrics": False,
        "smart_retry": True,
        "auto_quarantine": True,
        "auto_manifest": True,
        "auto_fade": True,
        "fix_tags": True,
        "export_previews": False,
        "auto_chapters": False,
        "auto_stereo_fix": True,
        "auto_mood_tag": True,
        "podcast_polish": False,
        "auto_dehum": False,
        "auto_declip": True,
        "auto_monobass": True,
        "analog_warmth": "subtle",
        "ultra_smooth": True,
        "name_template": "",
        "desc": "Master tối đa: Ensemble + DeReverb + DFNet3 + NovaSR + 2x Shift + MonoBass + Warmth nhẹ, FLAC 24-bit & SHA-256.",
    },
    "album_hifi": {
        "title": "Album Audiophile",
        "clean": "auto",
        "rate": "Giữ nguyên",
        "format": "flac24",
        "normalize": False,
        "lufs": "-18 LUFS (Hi-Fi/RG)",
        "package_rar": False,
        "trim_silence": False,
        "sponsorblock": False,
        "split_chapters": False,
        "qa": True,
        "album_rg": True,
        "ai_shifts": False,
        "keep_tree": True,
        "resume": True,
        "smart_organize": False,
        "smart_sort": False,
        "auto_cover": True,
        "auto_bpm_key": False,
        "companion_format": "Tắt",
        "archive_originals": False,
        "auto_rules": False,
        "auto_lyrics": False,
        "smart_retry": True,
        "auto_quarantine": True,
        "auto_manifest": True,
        "auto_fade": False,
        "fix_tags": False,
        "export_previews": False,
        "auto_chapters": False,
        "auto_stereo_fix": False,
        "auto_mood_tag": False,
        "podcast_polish": False,
        "auto_dehum": False,
        "auto_declip": False,
        "auto_monobass": False,
        "analog_warmth": "",
        "ultra_smooth": False,
        "name_template": "",
        "desc": "Bảo toàn 100% độ động gốc (DR14), không can thiệp màu âm, giữ cây thư mục album, ReplayGain 2.0 & SHA-256.",
    },
    "apple_alac": {
        "title": "Apple / Di động",
        "clean": "auto",
        "rate": "Tự động (Tối ưu)",
        "format": "alac",
        "normalize": True,
        "lufs": "-16 LUFS (Apple Music)",
        "package_rar": False,
        "trim_silence": True,
        "sponsorblock": True,
        "split_chapters": False,
        "qa": True,
        "album_rg": False,
        "ai_shifts": False,
        "keep_tree": True,
        "resume": True,
        "smart_organize": True,
        "smart_sort": True,
        "auto_cover": True,
        "auto_bpm_key": False,
        "companion_format": "Tắt",
        "archive_originals": False,
        "auto_rules": False,
        "auto_lyrics": True,
        "smart_retry": True,
        "auto_quarantine": False,
        "auto_manifest": False,
        "auto_fade": True,
        "fix_tags": True,
        "export_previews": False,
        "auto_chapters": False,
        "auto_stereo_fix": True,
        "auto_mood_tag": True,
        "podcast_polish": False,
        "auto_dehum": False,
        "auto_declip": True,
        "auto_monobass": False,
        "analog_warmth": "",
        "ultra_smooth": False,
        "name_template": "",
        "desc": "ALAC Lossless (.m4a) chuẩn Apple Music -16 LUFS, DeClip + StereoFix + bìa HD + Lyric LRCLIB cho iPhone/Mac.",
    },
    "podcast_voice": {
        "title": "Giọng nói / Podcast",
        "clean": "restore_pro",
        "rate": "48000 Hz",
        "format": "flac16",
        "normalize": True,
        "lufs": "-16 LUFS (Apple Music)",
        "package_rar": False,
        "trim_silence": True,
        "sponsorblock": False,
        "split_chapters": False,
        "qa": True,
        "album_rg": False,
        "ai_shifts": False,
        "keep_tree": True,
        "resume": True,
        "smart_organize": False,
        "smart_sort": True,
        "auto_cover": False,
        "auto_bpm_key": False,
        "companion_format": "Tắt",
        "archive_originals": False,
        "auto_rules": False,
        "auto_lyrics": False,
        "smart_retry": True,
        "auto_quarantine": False,
        "auto_manifest": False,
        "auto_fade": True,
        "fix_tags": True,
        "export_previews": False,
        "auto_chapters": True,
        "auto_stereo_fix": False,
        "auto_mood_tag": False,
        "podcast_polish": True,
        "auto_dehum": True,
        "auto_declip": True,
        "auto_monobass": False,
        "analog_warmth": "",
        "ultra_smooth": True,
        "name_template": "",
        "desc": "Chuyên Podcast/Giọng nói: Restore Pro + nén lặng & cân giọng + lọc ù 50/60Hz + DeClip + Chapter & -16 LUFS.",
    },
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

    if float(stats.get("flat_factor", 0.0)) > 0.0 or tp >= 1.0:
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
    if channels == 2 and rms_l is not None and rms_r is not None:
        if rms_l > -45.0 and rms_r < -65.0 and (rms_l - rms_r) >= 25.0:
            pre.append("pan=stereo|c0=c0|c1=c0")
            notes.append("mono_channel_rescue(L->LR)")
        elif rms_r > -45.0 and rms_l < -65.0 and (rms_r - rms_l) >= 25.0:
            pre.append("pan=stereo|c0=c1|c1=c1")
            notes.append("mono_channel_rescue(R->LR)")
        elif rms_l > -70.0 and rms_r > -70.0 and 2.0 <= abs(lr_diff) <= 10.0:
            atten = 10.0 ** (-min(6.0, abs(lr_diff)) / 20.0)
            if lr_diff > 0:
                pre.append(f"pan=stereo|c0={atten:.4f}*c0|c1=c1")
            else:
                pre.append(f"pan=stereo|c0=c0|c1={atten:.4f}*c1")
            notes.append(f"bal_LR({lr_diff:+.1f}dB)")
    if (
        channels == 2
        and float(stats.get("side_mid_db", 0.0)) < -45.0
        and float(stats.get("phase_corr", 0.0)) > 0.995
        and not stats.get("is_noisy_speech")
        and not stats.get("is_speech_tag")
    ):
        notes.append("dual_mono")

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
                "compand=attacks=0.02:decays=0.36:soft-knee=6:points=-80/-96|-50/-58|-38/-38|0/0",
            ])
            notes.append("denoise(medium)")
        elif noise_hi < -28.0:
            pre.extend([
                "afftdn=nr=24:nf=-24:tn=1",
                "compand=attacks=0.02:decays=0.36:soft-knee=6:points=-80/-100|-44/-58|-34/-34|0/0",
            ])
            notes.append("denoise(heavy)")
        else:
            pre.extend([
                "afftdn=nr=28:nf=-20:tn=1",
                "compand=attacks=0.02:decays=0.36:soft-knee=6:points=-80/-100|-42/-58|-32/-32|0/0",
                "afftdn=nr=10:nf=-34:tn=1",
            ])
            notes.append("denoise(extreme)")

    return pre, ", ".join(notes)


def build_transparent_filters(stats: dict[str, Any], channels: int = 2) -> tuple[list[str], str, bool]:
    """Build minimal corrective filters while preserving the source tonal balance.

    Transparent mode only repairs measurable faults such as inverted phase,
    mains hum, a dead stereo channel, DC offset, and hard clipping. It never
    applies broad EQ, denoising, stereo widening, or loudness makeup.
    """

    filters: list[str] = []
    notes: list[str] = []
    needs_limiter = False
    if abs(float(stats.get("dc_offset", 0.0) or 0.0)) > 0.001:
        filters.append("highpass=f=10:poles=1")
        notes.append("DC")
    if channels == 2 and stats.get("phase_inverted"):
        filters.append("aeval='val(0)|-val(1)'")
        notes.append("Phase")
    if stats.get("hum_50"):
        filters.append("bandreject=f=50:width_type=q:w=25")
        notes.append("Hum50")
    if stats.get("hum_60"):
        filters.append("bandreject=f=60:width_type=q:w=25")
        notes.append("Hum60")

    rms_l = stats.get("rms_left_db")
    rms_r = stats.get("rms_right_db")
    lr_diff = float(stats.get("lr_diff_db", 0.0) or 0.0)
    if channels == 2 and rms_l is not None and rms_r is not None:
        if rms_l > -45.0 and rms_r < -65.0 and (rms_l - rms_r) >= 25.0:
            filters.append("pan=stereo|c0=c0|c1=c0")
            notes.append("RescueL")
        elif rms_r > -45.0 and rms_l < -65.0 and (rms_r - rms_l) >= 25.0:
            filters.append("pan=stereo|c0=c1|c1=c1")
            notes.append("RescueR")
        elif rms_l > -70.0 and rms_r > -70.0 and 2.0 <= abs(lr_diff) <= 10.0:
            atten = 10.0 ** (-min(6.0, abs(lr_diff)) / 20.0)
            if lr_diff > 0:
                filters.append(f"pan=stereo|c0={atten:.4f}*c0|c1=c1")
            else:
                filters.append(f"pan=stereo|c0=c0|c1={atten:.4f}*c1")
            notes.append("Balance")

    if float(stats.get("flat_factor", 0.0) or 0.0) > 0.0 or float(stats.get("true_peak_db", -99.0)) >= 1.0:
        filters.insert(0, "adeclip")
        notes.append("DeClip")
    if (
        float(stats.get("true_peak_db", -99.0)) >= -0.2
        or float(stats.get("peak_db", -99.0)) >= -0.3
        or float(stats.get("flat_factor", 0.0) or 0.0) > 0.0
    ):
        needs_limiter = True
        notes.append("TruePeakGuard")
    return filters, f"Transparent({'+'.join(notes) if notes else 'clean'})", needs_limiter


def _measure_loudnorm_pass1(source: Path, ffmpeg: str, target_lufs: float = -14.0) -> dict[str, str] | None:
    """Measure exact EBU R128 parameters for linear 2-pass loudnorm."""
    cmd = [
        ffmpeg, "-hide_banner", "-nostdin", "-i", str(source),
        "-af", f"loudnorm=I={target_lufs:.1f}:TP=-1.2:LRA=11:print_format=json",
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
    target_lufs: float = -14.0,
) -> tuple[str | None, bool, str | None]:
    """Compute a dynamics-preserving linear gain filter targeting target_lufs."""
    lufs = float(stats["integrated_lufs"])
    tp = float(stats["true_peak_db"])

    def _loudnorm_fallback() -> tuple[str, bool, str]:
        if source is not None and ffmpeg:
            m = _measure_loudnorm_pass1(source, ffmpeg, target_lufs=target_lufs)
            if m is not None:
                flt = (
                    f"loudnorm=I={target_lufs:.1f}:TP=-1.2:LRA=11:"
                    f"measured_I={m['input_i']}:measured_TP={m['input_tp']}:"
                    f"measured_LRA={m['input_lra']}:measured_thresh={m['input_thresh']}:"
                    f"offset={m['target_offset']}:linear=true"
                )
                return flt, False, f"norm({target_lufs:.0f},2p)"
        return f"loudnorm=I={target_lufs:.1f}:TP=-1.2:LRA=11", False, f"norm({target_lufs:.0f},1p)"

    if lufs <= -60.0 or tp <= -90.0:
        return _loudnorm_fallback()

    plr_db = tp - lufs
    needed_gain = max(-12.0, min(12.0, target_lufs - lufs))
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
        return 15800 if int(stats.get("hf_cutoff_hz", 0) or 0) >= 19000 else 15000
    if source is not None:
        try:
            _, _, _, _, b14_db, b17_db, b20_db, xo = _estimate_noise_profile(source, duration_sec, 2)
            if xo > 0:
                return xo
            if (b14_db - b17_db) < 18.0 and (b17_db - b20_db) >= 18.0:
                return 15800
        except Exception:
            pass
    return 15000


def _build_sr_lo_chain(xover_hz: int = 15000) -> str:
    """Narrow (±600 Hz) complementary constant-power linear-phase lowpass time-aligned with SR hi-band."""
    return (
        f"firequalizer=gain_entry='entry(0,0);entry({xover_hz - 600},0);entry({xover_hz - 300},-0.7);"
        f"entry({xover_hz},-3.0);entry({xover_hz + 300},-10.0);entry({xover_hz + 600},-90)':delay=0.02"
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

        m_lo = (freqs >= float(xover_hz - 2200)) & (freqs <= float(xover_hz - 1200))
        m_src = (freqs >= float(xover_hz - 1200)) & (freqs <= float(xover_hz - 300))
        if xover_hz < 17000:
            # Skip 16000 Hz and 16807 Hz carrier bins when measuring NovaSR musical level
            m_nv = (
                (freqs >= float(xover_hz + 300))
                & (freqs <= float(xover_hz + 1200))
                & ~((freqs >= 15900.0) & (freqs <= 16100.0))
                & ~((freqs >= 16700.0) & (freqs <= 16900.0))
            )
        else:
            m_nv = (freqs >= float(xover_hz + 300)) & (freqs <= float(xover_hz + 1200))
        if not np.any(m_lo) or not np.any(m_src) or not np.any(m_nv):
            return 0.0, 1.8
        lo_db = 10.0 * math.log10(max(float(np.mean(psd_src[m_lo])), 1e-18))
        src_db = 10.0 * math.log10(max(float(np.mean(psd_src[m_src])), 1e-18))
        nv_db = 10.0 * math.log10(max(float(np.mean(psd_nv[m_nv])), 1e-18))
        pk_src_db = 10.0 * math.log10(max(float(np.mean(pk_src[m_src])), 1e-18))
        pk_nv_db = 10.0 * math.log10(max(float(np.mean(pk_nv[m_nv])), 1e-18))
        if src_db < -95.0 or nv_db < -95.0:
            return 0.0, 1.8

        # Also compute 1-second 32k-FFT peak-hold matching hires-audio-checker
        nfft_pk = 32768
        step_pk = 48000
        gain_max = 20.0
        if n >= nfft_pk:
            n_win = max(1, (n - nfft_pk) // step_pk + 1)
            win_pk = np.hanning(nfft_pk).astype(np.float32)
            f_pk = np.fft.rfftfreq(nfft_pk, 1.0 / 48000.0)
            frames_s = np.stack([a_src[i * step_pk : i * step_pk + nfft_pk] * win_pk for i in range(n_win)], axis=0)
            frames_n = np.stack([a_nv[i * step_pk : i * step_pk + nfft_pk] * win_pk for i in range(n_win)], axis=0)
            ph_src = np.max(np.abs(np.fft.rfft(frames_s, axis=1)) ** 2, axis=0)
            ph_nv = np.max(np.abs(np.fft.rfft(frames_n, axis=1)) ** 2, axis=0)
            mp_src = (f_pk >= float(xover_hz - 1200)) & (f_pk <= float(xover_hz - 300))
            if xover_hz < 17000:
                mp_nv = (
                    (f_pk >= float(xover_hz + 300))
                    & (f_pk <= float(xover_hz + 1200))
                    & ~((f_pk >= 15900.0) & (f_pk <= 16100.0))
                    & ~((f_pk >= 16700.0) & (f_pk <= 16900.0))
                )
            else:
                mp_nv = (f_pk >= float(xover_hz + 300)) & (f_pk <= float(xover_hz + 1200))
            if np.any(mp_src) and np.any(mp_nv):
                ph_src_db = 10.0 * math.log10(max(float(np.mean(ph_src[mp_src])), 1e-18))
                ph_nv_db = 10.0 * math.log10(max(float(np.mean(ph_nv[mp_nv])), 1e-18))
            else:
                ph_src_db, ph_nv_db = pk_src_db, pk_nv_db
        else:
            ph_src_db, ph_nv_db = pk_src_db, pk_nv_db

        slope_db_per_khz = max(0.8, min(3.5, (lo_db - src_db) / 1.45))
        drop_db = (target_drop_db if target_drop_db is not None else slope_db_per_khz * 1.50) + bright_extra_db
        gain_mean = (src_db - drop_db) - nv_db
        gain_p95 = (pk_src_db - drop_db) - pk_nv_db
        gain_max = (ph_src_db - drop_db) - ph_nv_db
        gain_db = max(-8.0, min(20.0, min(gain_mean, gain_p95, gain_max)))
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
    """Exact-depth 16 kHz carrier-trimmed 64-bit EQ + narrow constant-power FIR chain for NovaSR."""
    notch = "equalizer=f=16000:t=q:w=800:g=-30:r=f64," if xover_hz < 17000 else ""
    curve = (
        f"entry(0,-90);entry({xover_hz - 600},-90);entry({xover_hz - 300},-10.0);"
        f"entry({xover_hz},-3.0);entry({xover_hz + 300},-0.7);entry({xover_hz + 600},0);"
        "entry(21500,-1.5);entry(23000,-6.0);entry(23900,-12.0)"
    )
    return (
        f"{notch}"
        f"firequalizer=gain_entry='{curve}':delay=0.02,"
        f"volume={nv_gain_db:+.2f}dB"
    )


def _build_apbwe_hi_chain(gain_db: float, xover_hz: int = 15000, slope_db_per_khz: float = 1.8) -> str:
    """Narrow (±600 Hz) constant-power crossover + natural downward slope starting right at xover_hz."""
    slope = min(float(slope_db_per_khz), 2.8)
    g225 = -slope * max(0.0, (22500 - xover_hz) / 1000.0)
    pts = [
        "entry(0,-90)",
        f"entry({xover_hz - 600},-90)",
        f"entry({xover_hz - 300},-10.0)",
        f"entry({xover_hz},-3.0)",
        f"entry({xover_hz + 300},{-0.7 - 0.3 * slope:.2f})",
        f"entry({xover_hz + 600},{-0.6 * slope:.2f})",
        f"entry(22500,{g225:.1f})",
        f"entry(23800,{g225 - 4.0:.1f})",
    ]
    return f"firequalizer=gain_entry='{';'.join(pts)}':delay=0.02,volume={gain_db:+.2f}dB"




def _compute_apbwe_shaped_hi_chain(
    source: Path,
    sr_wav: Path,
    xover_hz: int = 15000,
    duration_sec: float = 0.0,
    bright_extra_db: float = 0.0,
    is_novasr: bool = False,
) -> str:
    """Measure whole-file 1s 32k-FFT peak-hold & shape AP-BWE/NovaSR hi-band for monotonic roll-off."""
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        gain_db, sr_slope = _compute_sr_match_and_slope(
            source, sr_wav, duration_sec=duration_sec, target_drop_db=2.5 if is_novasr else None,
            xover_hz=xover_hz, bright_extra_db=bright_extra_db,
        )
        return _build_novasr_hi_chain(gain_db, xover_hz=xover_hz) if is_novasr else _build_apbwe_hi_chain(gain_db, xover_hz=xover_hz, slope_db_per_khz=sr_slope)
    try:
        import numpy as np

        with ThreadPoolExecutor(max_workers=2) as rd_ex:
            f_src = rd_ex.submit(_stream_whole_file_ph_and_psd, ffmpeg, source)
            f_nv = rd_ex.submit(_stream_whole_file_ph_and_psd, ffmpeg, sr_wav)
            res_src = f_src.result()
            res_nv = f_nv.result()
        if res_src is None or res_nv is None:
            gain_db, sr_slope = _compute_sr_match_and_slope(
                source, sr_wav, duration_sec=duration_sec, target_drop_db=2.5 if is_novasr else None,
                xover_hz=xover_hz, bright_extra_db=bright_extra_db,
            )
            return _build_novasr_hi_chain(gain_db, xover_hz=xover_hz) if is_novasr else _build_apbwe_hi_chain(gain_db, xover_hz=xover_hz, slope_db_per_khz=sr_slope)

        ph_src, psd_src = res_src
        ph_nv, psd_nv = res_nv
        nfft_pk = 32768
        hop = 16384
        f_pk = np.fft.rfftfreq(nfft_pk, 1.0 / 48000.0)
        f_w = np.fft.rfftfreq(hop, 1.0 / 48000.0)

        m_lo = (f_w >= float(xover_hz - 2500)) & (f_w <= float(xover_hz - 1500))
        m_src = (f_w >= float(xover_hz - 1500)) & (f_w <= float(xover_hz - 500))
        lo_db = 10.0 * math.log10(max(float(np.mean(psd_src[m_lo])), 1e-18))
        src_db = 10.0 * math.log10(max(float(np.mean(psd_src[m_src])), 1e-18))
        slope = max(1.4, min(2.8, lo_db - src_db))

        mw_ref = (f_w >= float(xover_hz - 1000)) & (f_w <= float(xover_hz - 200))
        mp_ref = (f_pk >= float(xover_hz - 1000)) & (f_pk <= float(xover_hz - 200))
        ref_psd_db = 10.0 * math.log10(max(float(np.mean(psd_src[mw_ref])), 1e-18))
        ref_pk_db = 10.0 * math.log10(max(float(np.mean(ph_src[mp_ref])), 1e-18))
        if ref_psd_db < -98.0:
            gain_db, sr_slope = _compute_sr_match_and_slope(
                source, sr_wav, duration_sec=duration_sec, target_drop_db=2.5 if is_novasr else None,
                xover_hz=xover_hz, bright_extra_db=bright_extra_db,
            )
            return _build_novasr_hi_chain(gain_db, xover_hz=xover_hz) if is_novasr else _build_apbwe_hi_chain(gain_db, xover_hz=xover_hz, slope_db_per_khz=sr_slope)

        centers = list(range(xover_hz + 500, 22800, 500))
        if not centers or centers[-1] < 22250:
            centers.append(22500)
        gains: list[float] = []
        for fc in centers:
            mw = (f_w >= float(fc - 250)) & (f_w < float(fc + 250))
            mp = (f_pk >= float(fc - 250)) & (f_pk < float(fc + 250))
            if is_novasr and xover_hz < 17000:
                mw = mw & ~((f_w >= 15900.0) & (f_w <= 16100.0)) & ~((f_w >= 16700.0) & (f_w <= 16900.0))
                mp = mp & ~((f_pk >= 15900.0) & (f_pk <= 16100.0)) & ~((f_pk >= 16700.0) & (f_pk <= 16900.0))
            nv_psd_db = 10.0 * math.log10(max(float(np.mean(psd_nv[mw])), 1e-18)) if np.any(mw) else -120.0
            nv_pk_db = 10.0 * math.log10(max(float(np.mean(ph_nv[mp])), 1e-18)) if np.any(mp) else -120.0
            if nv_psd_db < -115.0:
                gains.append(gains[-1] - slope * 0.5 if gains else 0.0)
            else:
                dist_khz = (fc - (xover_hz - 600)) / 1000.0
                target_psd_db = ref_psd_db - bright_extra_db - slope * dist_khz
                target_pk_db = ref_pk_db - bright_extra_db - slope * dist_khz
                g_psd = target_psd_db - nv_psd_db
                g_pk = target_pk_db - nv_pk_db
                g = min(g_psd, g_pk)
                gains.append(max(-24.0, min(24.0, g)))

        # Light 3-tap smoothing [0.15, 0.70, 0.15] preserves g0 and flattens resonance humps
        g_arr = np.asarray(gains, dtype=np.float64)
        g_pad = np.pad(g_arr, (1, 1), mode="edge")
        g_smooth = np.convolve(g_pad, np.array([0.15, 0.70, 0.15]), mode="valid")
        g0 = float(g_smooth[0])
        g_last = float(g_smooth[-1])
        g_xo = g0 + 0.5 * slope

        pts = [
            "entry(0,-90)",
            f"entry({xover_hz - 600},-90)",
            f"entry({xover_hz - 300},{g_xo - 10.0:.2f})",
            f"entry({xover_hz},{g_xo - 3.0:.2f})",
            f"entry({xover_hz + 300},{g0 + 0.2 * slope - 0.7:.2f})",
        ]
        for fc, g in zip(centers, g_smooth):
            pts.append(f"entry({fc},{float(g):.2f})")
        pts.append(f"entry(23800,{g_last - 6.0:.2f})")
        notch = "equalizer=f=16000:t=q:w=800:g=-30:r=f64," if (is_novasr and xover_hz < 17000) else ""
        return f"{notch}firequalizer=gain_entry='{';'.join(pts)}':delay=0.02"
    except Exception:
        gain_db, sr_slope = _compute_sr_match_and_slope(
            source, sr_wav, duration_sec=duration_sec, target_drop_db=2.5 if is_novasr else None,
            xover_hz=xover_hz, bright_extra_db=bright_extra_db,
        )
        return _build_novasr_hi_chain(gain_db, xover_hz=xover_hz) if is_novasr else _build_apbwe_hi_chain(gain_db, xover_hz=xover_hz, slope_db_per_khz=sr_slope)


@lru_cache(maxsize=4)
def _ffmpeg_afir_supports_irnorm(ffmpeg_exe: str) -> bool:
    """Return True if the active FFmpeg build supports afir's irnorm option (>= 5.x)."""
    try:
        res = subprocess.run(
            [ffmpeg_exe, "-hide_banner", "-h", "filter=afir"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            creationflags=_SUBPROCESS_FLAGS,
            timeout=5,
        )
        return "irnorm" in (res.stdout or "")
    except Exception:
        return False


def _detect_trim_bounds(
    path: Path,
    ffmpeg_exe: str,
    duration_sec: float,
    threshold_db: float = -55.0,
    min_dur: float = 0.15,
) -> tuple[float, float | None]:
    """Scan only the first 10s and last 10s via silencedetect to avoid full-track areverse RAM buffering."""
    if duration_sec <= 1.0:
        return 0.0, None
    trim_start = 0.0
    trim_end: float | None = None
    scan_win = min(10.0, duration_sec * 0.45)
    try:
        r1 = subprocess.run(
            [
                ffmpeg_exe, "-hide_banner", "-nostdin", "-t", f"{scan_win:.2f}",
                "-i", str(path), "-af", f"silencedetect=n={threshold_db}dB:d={min_dur}",
                "-f", "null", "-",
            ],
            capture_output=True, text=True, encoding="utf-8", errors="replace",
            creationflags=_SUBPROCESS_FLAGS, timeout=15,
        )
        m_st = re.search(r"silence_start:\s*([0-9.]+)", r1.stderr or "")
        m_en = re.search(r"silence_end:\s*([0-9.]+)", r1.stderr or "")
        if m_st and m_en and float(m_st.group(1)) <= 0.08:
            cand = float(m_en.group(1))
            if 0.05 < cand < duration_sec - 0.5:
                trim_start = cand
    except Exception:
        pass
    if duration_sec > 2.0:
        try:
            r2 = subprocess.run(
                [
                    ffmpeg_exe, "-hide_banner", "-nostdin", "-sseof", f"-{scan_win:.2f}",
                    "-i", str(path), "-af", f"silencedetect=n={threshold_db}dB:d={min_dur}",
                    "-f", "null", "-",
                ],
                capture_output=True, text=True, encoding="utf-8", errors="replace",
                creationflags=_SUBPROCESS_FLAGS, timeout=15,
            )
            starts = [float(x) for x in re.findall(r"silence_start:\s*([0-9.]+)", r2.stderr or "")]
            ends = [float(x) for x in re.findall(r"silence_end:\s*([0-9.]+)", r2.stderr or "")]
            if starts and (not ends or starts[-1] > ends[-1]):
                abs_end = max(trim_start + 0.5, (duration_sec - scan_win) + starts[-1])
                if abs_end < duration_sec - 0.05:
                    trim_end = abs_end
        except Exception:
            pass
    return trim_start, trim_end


def _apply_trim_silence(
    filters: list[str],
    notes_list: list[str],
    work_source: Path,
    ffmpeg_exe: str,
    duration_sec: float,
) -> None:
    t_st, t_en = _detect_trim_bounds(work_source, ffmpeg_exe, duration_sec)
    if t_st > 0.05 or t_en is not None:
        parts = []
        if t_st > 0.05:
            parts.append(f"start={t_st:.3f}")
        if t_en is not None:
            parts.append(f"end={t_en:.3f}")
        filters.insert(0, f"atrim={':'.join(parts)},asetpts=PTS-STARTPTS,afade=t=in:st=0:d=0.012")
    notes_list.append("trim_silence")


def _build_parallel_ir_stage(
    in_lbl: str,
    ir_idx: int,
    hp_hz: int,
    lp_hz: int,
    wet: float,
    out_lbl: str,
) -> str:
    """Apply Abbey-Road band-limited parallel convolution reverb preserving 0 dB dry signal."""
    ff = shutil.which("ffmpeg") or "ffmpeg"
    irnorm_opt = ":irnorm=-1" if _ffmpeg_afir_supports_irnorm(ff) else ""
    return (
        f"[{in_lbl}]asplit=2[{out_lbl}_dry][{out_lbl}_snd];"
        f"[{out_lbl}_snd]highpass=f={hp_hz}:poles=2,lowpass=f={lp_hz}:poles=2[{out_lbl}_f];"
        f"[{out_lbl}_f][{ir_idx}:a:0]afir=dry=1:wet=1:gtype=none{irnorm_opt},volume={wet:.4f}[{out_lbl}_rev];"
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
    models_dir = (_ROOT_DIR / "models")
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
        (models_dir / "dnsmos_sig_bak_ovr.onnx").is_file(),
        (models_dir / "yamnet.onnx").is_file(),
        (models_dir / "realesrgan_x4_fp16.onnx").is_file(),
        (models_dir / "whisper" / "encoder_model_int8.onnx").is_file(),
    ])
    threads = max(4, (os.cpu_count() or 4) - 2)
    try:
        import onnxruntime as ort
        from ai_ort import describe_accel

        provs = ort.get_available_providers()
        accel = describe_accel(provs)
    except Exception:
        accel = "FFmpeg DSP"
    return f"AI Engine: {accel} ({threads} luồng tối ưu) | {ready_count}/15 mô hình ONNX sẵn sàng"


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
    target_lufs: float = -14.0,
    trim_silence: bool = False,
    run_qa: bool = False,
    smart_organize: bool = False,
    auto_cover: bool = False,
    auto_bpm_key: bool = False,
    companion_format: str = "",
    auto_lyrics: bool = False,
    name_template: str = "",
    auto_quarantine: bool = False,
    auto_fade: bool = False,
    fix_tags: bool = False,
    auto_stereo_fix: bool = False,
    auto_mood_tag: bool = False,
    podcast_polish: bool = False,
    auto_dehum: bool = False,
    auto_declip: bool = False,
    auto_monobass: bool = False,
    analog_warmth: str = "",
    ultra_smooth: bool = False,
    routing_duration_sec: float = 0.0,
    spectral_fallback: bool = True,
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

    smart_rate = (sample_rate == -1)
    target_rate = None if (sample_rate is None or sample_rate in (0, -1)) else sample_rate
    if target_rate is not None and not 8000 <= target_rate <= 384000:
        raise ValueError("Sample rate đích phải từ 8000 đến 384000 Hz (0 = giữ nguyên, -1 = tự động)")

    if target_rate is not None:
        if output_format == "opus" and target_rate > 48000:
            target_rate = 48000
        elif output_format == "m4a" and target_rate > 96000:
            target_rate = 96000
        elif output_format == "alac" and target_rate > 192000:
            target_rate = 192000

    info = (
        inspect_audio(source)
        if shutil.which("ffprobe")
        else {"sample_rate": 0, "has_cover": False, "duration": 0.0, "channels": 2}
    )
    source_rate = int(info.get("sample_rate", 0) or 0)
    duration_sec = float(info.get("duration", 0.0) or 0.0)
    eff_route_dur = float(routing_duration_sec) if float(routing_duration_sec or 0.0) > 0.0 else duration_sec
    channels = int(info.get("channels", 2) or 2)
    ext = OUTPUT_FORMATS[output_format]["ext"]

    do_resample = target_rate is not None and (not source_rate or target_rate > source_rate)
    if not smart_rate and not do_resample and clean == "off" and not normalize and source.suffix.lower() == f".{ext}":
        return None

    folder = output_dir.expanduser().resolve() if output_dir else source.parent
    folder.mkdir(parents=True, exist_ok=True)

    base_stem = source.stem
    if smart_organize:
        import smart_meta

        base_stem = smart_meta.clean_output_stem(source.stem)
        artist_sub = smart_meta.infer_artist_folder(source)
        if artist_sub and folder.name.lower() != artist_sub.lower():
            folder = folder / artist_sub
            folder.mkdir(parents=True, exist_ok=True)

    suffix_parts: list[str] = []
    if do_resample and target_rate is not None:
        suffix_parts.append(f"{target_rate}Hz")
    elif smart_rate:
        suffix_parts.append("smartHz")
    if clean != "off":
        suffix_parts.append(clean)
    if normalize:
        suffix_parts.append("norm")
    if not suffix_parts:
        suffix_parts.append(output_format)
    dest = folder / f"{base_stem}_{'_'.join(suffix_parts)}.{ext}"

    used_template = False
    tpl_raw = (name_template or "").strip()
    if tpl_raw:
        import smart_rename

        resolved_tpl = smart_rename.BUILTIN_TEMPLATES.get(tpl_raw, tpl_raw).strip()
        if resolved_tpl:
            raw_tags = info.get("tags") if isinstance(info.get("tags"), dict) else None
            tokens = smart_rename.extract_track_tokens(
                source,
                sample_rate=int(target_rate or source_rate or 48000),
                output_format=output_format,
                tags=raw_tags,
            )
            dest = smart_rename.render_output_path(tpl_raw, tokens, folder, ext)
            dest.parent.mkdir(parents=True, exist_ok=True)
            used_template = True

    if dest.resolve() == source:
        raise ValueError("Tệp đầu ra trùng với tệp đầu vào")
    if dest.exists() and not overwrite:
        if skip_existing and dest.stat().st_size > 0:
            return None
        raise FileExistsError(f"Đã tồn tại: {dest} (dùng --overwrite để ghi đè hoặc --resume để bỏ qua)")

    import smart_system

    est_mb = (
        max(32.0, min(2048.0, (duration_sec / 60.0) * (35.0 if output_format in ("flac24", "wav24") else 15.0)))
        if duration_sec > 0
        else 32.0
    )
    ok_disk, free_mb = smart_system.check_disk_space_mb(folder, required_mb=est_mb)
    if not ok_disk:
        raise OSError(f"Không đủ dung lượng ổ đĩa tại {folder}: còn {free_mb:.0f} MB, cần tối thiểu ~{est_mb:.0f} MB.")

    temp_ctx: tempfile.TemporaryDirectory[str] | None = None
    work_source: Path = source
    sr_wav_path: Path | None = None
    stem_paths: tuple[Path, Path] | None = None
    stem_air_wav: Path | None = None
    stem_df3_used = False
    demucs_paths: dict[str, Path] | None = None

    try:
        filters: list[str] = []
        notes_list: list[str] = ["SmartOrg"] if smart_organize else []
        if used_template:
            notes_list.append("Template")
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
        studio_clean_bypass = False
        auto_processing_level = "balanced"
        musical_cfg: dict[str, Any] | None = None
        vocal_ir_path: Path | None = None
        room_ir_path: Path | None = None

        if clean in {"auto", "transparent", "normalize", "restore_pro", "musical_4stem"} or normalize:
            if clean == "auto":
                tag_fut = None
                tag_ex: ThreadPoolExecutor | None = None
                try:
                    import ai_tagger

                    if ai_tagger.is_available():
                        tag_ex = ThreadPoolExecutor(max_workers=1)
                        tag_fut = tag_ex.submit(ai_tagger.classify_audio, source, 30.0, duration_sec)
                except Exception:
                    tag_fut = None
                stats = analyze_signal(source, duration=duration_sec, channels=channels)
                if tag_fut is not None:
                    try:
                        tag_info = tag_fut.result(timeout=15.0)
                        if tag_info:
                            stats["yamnet_tag"] = tag_info
                            stats["genre_hint"] = tag_info.get("genre_hint", "music")
                            stats["is_instrumental_only"] = bool(tag_info.get("is_instrumental_only"))
                            stats["is_live_recording"] = bool(tag_info.get("is_live_recording"))
                            if tag_info.get("is_speech_only"):
                                stats["is_speech_tag"] = True
                            elif tag_info.get("is_acoustic_classical"):
                                stats["is_classical_tag"] = True
                    except Exception:
                        pass
                if tag_ex is not None:
                    tag_ex.shutdown(wait=False)
            else:
                stats = analyze_signal(source, duration=duration_sec, channels=channels)

        shift_tag = "+2xShift" if ai_shifts >= 2 else ""
        src_codec = str(info.get("codec", "") or "").lower()
        src_bitrate = int(info.get("bit_rate", 0) or 0)
        _low_br_limits = {
            "mp3": 160000,
            "aac": 128000,
            "wmav2": 128000,
            "vorbis": 128000,
            "opus": 96000,
        }
        is_low_bitrate_lossy = (
            src_codec in _low_br_limits
            and 0 < src_bitrate <= _low_br_limits[src_codec]
        )

        if clean == "transparent":
            if stats is None:
                stats = analyze_signal(source, duration=duration_sec, channels=channels)
            transparent_pre, transparent_note, transparent_limiter = build_transparent_filters(stats, channels)
            filters.extend(transparent_pre)
            need_limiter = transparent_limiter
            notes_list.append(transparent_note)
        elif clean == "master_ai":
            import ai_apollo
            import ai_df3
            import ai_sr
            import ai_stem

            if not ai_stem.is_available():
                raise RuntimeError(
                    "Thiếu onnxruntime hoặc models/Kim_Vocal_2.onnx để chạy AI Master Toàn Diện."
                )
            temp_ctx = tempfile.TemporaryDirectory(prefix="master_ai_")
            if is_low_bitrate_lossy and eff_route_dur <= 600.0 and ai_apollo.is_available():
                apollo_pre = Path(temp_ctx.name) / "apollo_pre_44k.wav"
                ai_apollo.run_apollo(
                    work_source,
                    apollo_pre,
                    channels=channels,
                    shifts=1,
                    cancel_event=cancel_event,
                    progress_cb=lambda p, sp: progress_cb(p * 0.15, sp) if progress_cb else None,
                )
                work_source = apollo_pre
                notes_list.append("ApolloPre")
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
                work_source,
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
            if os.environ.get("AUDIO_CUDA_KEEP_MODELS", "").strip().lower() not in ("1", "true", "yes"):
                ai_stem.release_mdx_session()
            import ai_ort
            if use_df3_voc and use_nova and "CUDAExecutionProvider" in ai_ort.get_ort_providers():
                df3_pct = [0.0]
                nova_pct = [0.0]
                prog_lk = threading.Lock()

                def _df3_cb(p: float, sp: str) -> None:
                    with prog_lk:
                        df3_pct[0] = float(p)
                        if progress_cb:
                            progress_cb(55.0 + df3_pct[0] * 0.15 + nova_pct[0] * 0.10, sp)

                def _nova_cb(p: float, sp: str) -> None:
                    with prog_lk:
                        nova_pct[0] = float(p)
                        if progress_cb:
                            progress_cb(55.0 + df3_pct[0] * 0.15 + nova_pct[0] * 0.10, sp)

                with ThreadPoolExecutor(max_workers=2) as par_ex:
                    f_df3 = par_ex.submit(
                        ai_df3.run_df3,
                        v_stage,
                        Path(temp_ctx.name) / "vocal_df3.wav",
                        channels=2,
                        cancel_event=cancel_event,
                        progress_cb=_df3_cb,
                        atten_lim_db=20.0,
                    )
                    f_nova = par_ex.submit(
                        ai_sr.run_novasr,
                        work_source,
                        Path(temp_ctx.name) / "air_48k.wav",
                        channels=2,
                        cancel_event=cancel_event,
                        progress_cb=_nova_cb,
                    )
                    v_stage = f_df3.result()
                    stem_air_wav = f_nova.result()
                stem_df3_used = True
            else:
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
                        work_source,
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
                if eff_route_dur <= 900.0 and ai_sr.is_apbwe_available():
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
        elif clean == "ultra_clean":
            import ai_df3
            import smart_denoise_max
            import smart_hum

            noise_prof = smart_denoise_max.analyze_noise_profile(source, ffmpeg=ffmpeg)
            used_df3 = False
            if ai_df3.is_available():
                temp_ctx = tempfile.TemporaryDirectory(prefix="ultra_clean_")
                sr_wav_path = Path(temp_ctx.name) / "ultra_df3_48k.wav"

                def _on_uc_prog(pct: float, sp: str) -> None:
                    if progress_cb:
                        progress_cb(pct * 0.70, sp)

                ai_df3.run_df3(
                    source,
                    sr_wav_path,
                    channels=channels,
                    cancel_event=cancel_event,
                    progress_cb=_on_uc_prog,
                    atten_lim_db=float(noise_prof["recommended_df3_atten_db"]),
                )
                auto_neural_full = True
                used_df3 = True

            filters.extend(
                smart_denoise_max.build_ultra_smooth_denoise_filters(
                    noise_prof,
                    strength="max",
                    preserve_air=True,
                    skip_primary_ai=used_df3,
                )
            )
            if not auto_dehum:
                try:
                    hum_info = smart_hum.detect_mains_hum(source, ffmpeg=ffmpeg)
                    hum_flts = smart_hum.build_hum_notch_filters(hum_info)
                    if hum_flts:
                        filters.extend(hum_flts)
                except Exception:
                    pass
            need_limiter = True
            ultra_smooth = True
            notes_list.append(f"UltraClean({noise_prof['tier']}{'+DF3' if used_df3 else '+DSP'})")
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
                shifts=ai_shifts,
                cancel_event=cancel_event,
                progress_cb=_on_ai_prog,
            )
            auto_neural_full = True
            if normalize:
                stats = analyze_signal(sr_wav_path)
            shift_tag = "+2xShift" if ai_shifts >= 2 else ""
            notes_list.append(f"Apollo(Universal AI{shift_tag})")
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

        auto_plan: dict[str, Any] | None = None
        if clean == "auto" and stats is not None:
            hf_cutoff = bool(stats.get("hf_cutoff")) and not (
                source_rate >= 88200 and float(stats.get("hf_cliff_db", 0.0)) < 24.0
            )
            auto_neural_used = False

            import ai_apollo
            import ai_musical
            import ai_sr
            import ai_stem
            import auto_router

            auto_plan = auto_router.compute_auto_plan(info, stats, eff_route_dur, channels)
            notes_list.append(auto_plan["summary_tag"])
            auto_processing_level = str(auto_plan.get("processing_level", "balanced"))
            notes_list.append(f"AutoLevel({auto_processing_level})")

            if auto_plan["is_studio_clean"]:
                musical_cfg = {"enabled": False}
                studio_clean_bypass = bool(
                    not normalize
                    and not do_resample
                    and reference is None
                    and not trim_silence
                    and not auto_fade
                    and not fix_tags
                    and not auto_stereo_fix
                    and not auto_mood_tag
                    and not auto_bpm_key
                    and not auto_lyrics
                    and not auto_cover
                    and not auto_dehum
                    and not auto_declip
                    and not auto_monobass
                    and not podcast_polish
                    and not (analog_warmth or "").strip()
                )
                if studio_clean_bypass:
                    need_limiter = False
                    notes_list.append("StudioBypass(bit-preserving)")
                else:
                    auto_pre, auto_note = build_auto_filters(
                        stats, normalize=normalize, channels=channels, skip_denoise=True
                    )
                    filters.extend(auto_pre)
                    notes_list.append(auto_note)
            else:
                if auto_plan["use_apollo"] and ai_apollo.is_available():
                    if temp_ctx is None:
                        temp_ctx = tempfile.TemporaryDirectory(prefix="autoapollo_")
                    apollo_pre = Path(temp_ctx.name) / "apollo_auto_44k.wav"
                    ai_apollo.run_apollo(
                        work_source,
                        apollo_pre,
                        channels=channels,
                        shifts=1,
                        cancel_event=cancel_event,
                        progress_cb=lambda p, sp: progress_cb(p * 0.20, sp) if progress_cb else None,
                    )
                    work_source = apollo_pre
                    notes_list.append("Apollo(auto-lowbr)")

                if auto_plan["use_dereverb"] and ai_stem.is_dereverb_available():
                    if temp_ctx is None:
                        temp_ctx = tempfile.TemporaryDirectory(prefix="autoderev_")
                    drv_pre = Path(temp_ctx.name) / "derev_auto_44k.wav"
                    ai_stem.run_dereverb(
                        work_source,
                        drv_pre,
                        shifts=1,
                        wet_mix=0.35,
                        cancel_event=cancel_event,
                        progress_cb=lambda p, sp: progress_cb(p * 0.25, sp) if progress_cb else None,
                    )
                    work_source = drv_pre
                    notes_list.append("DeRev(auto-live)")

                if auto_processing_level == "light":
                    musical_cfg = {"enabled": False}
                else:
                    musical_cfg = ai_musical.compute_musical_profile(
                        stats,
                        channels=channels,
                        duration_sec=eff_route_dur,
                        has_stem_ai=ai_stem.is_available(),
                        auto_plan=auto_plan,
                    )
                want_stem_musical = bool(
                    auto_processing_level != "light"
                    and musical_cfg.get("enabled")
                    and musical_cfg.get("use_stems")
                )
                need_apbwe_auto = (
                    auto_processing_level != "light"
                    and not stats.get("is_noisy_speech")
                    and not stats.get("is_speech_tag")
                    and not stats.get("is_classical_tag")
                    and (0 < source_rate <= 22050 or hf_cutoff)
                    and eff_route_dur <= 900.0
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
                            work_source,
                            sr_wav_path,
                            channels=channels,
                            cancel_event=cancel_event,
                            progress_cb=_on_apbwe_bg,
                            gpu_ready_event=apbwe_gpu_ready,
                        )

                    try:
                        v_out, i_out = ai_stem.separate_stems(
                            work_source,
                            v_wav,
                            i_wav,
                            shifts=ai_shifts,
                            cancel_event=cancel_event,
                            progress_cb=_on_auto_stem,
                        )
                        stem_paths = (v_out, i_out)
                        auto_musical_stem = True
                    except InterruptedError:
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
                        apbwe_fut = None
                        try:
                            ai_stem.release_mdx_session()
                        except Exception:
                            pass
                        try:
                            ai_sr.release_sessions()
                        except Exception:
                            pass
                        try:
                            ai_apollo.clear_apollo_cache()
                        except Exception:
                            pass
                        stem_paths = None
                        auto_musical_stem = False
                        notes_list.append("AutoFallback(DSP)")
                    finally:
                        if apbwe_gpu_ready is not None:
                            apbwe_gpu_ready.set()

                if stats.get("is_noisy_speech") and eff_route_dur <= 600.0:
                    import ai_df3

                    if ai_df3.is_available():
                        if temp_ctx is None:
                            temp_ctx = tempfile.TemporaryDirectory(prefix="autodf3_")
                        sr_wav_path = Path(temp_ctx.name) / "df3_48k.wav"
                        ai_df3.run_df3(
                            work_source,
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
                                work_source,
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
                    elif auto_processing_level != "light" and (0 < source_rate <= 22050 or (hf_cutoff and not stats.get("is_classical_tag"))) and eff_route_dur <= 21600.0 and ai_sr.is_novasr_available():
                        if temp_ctx is None:
                            temp_ctx = tempfile.TemporaryDirectory(prefix="autonova_")
                        sr_wav_path = Path(temp_ctx.name) / "nova_48k.wav"
                        ai_sr.run_novasr(
                            work_source,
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
                        auto_use_sr = auto_processing_level != "light" and ((0 < source_rate <= 22050 and eff_route_dur <= 600.0) or (
                            hf_cutoff and not stats.get("is_classical_tag") and eff_route_dur <= 600.0
                        ))
                        if auto_use_sr and ai_sr.is_available():
                            if temp_ctx is None:
                                temp_ctx = tempfile.TemporaryDirectory(prefix="autonr_")
                            sr_wav_path = Path(temp_ctx.name) / "sr_48k.wav"
                            ai_sr.run_neural_restore(
                                work_source,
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
                        elif hf_cutoff and not stats.get("is_classical_tag"):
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
                if auto_plan["genre_eq_filters"]:
                    filters.extend(auto_plan["genre_eq_filters"])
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
                "compand=attacks=0.02:decays=0.36:soft-knee=6:points=-80/-100|-44/-58|-32/-32|0/0",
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
                "compand=attacks=0.02:decays=0.36:soft-knee=6:points=-80/-100|-45/-58|-33/-33|0/0",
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
        elif clean not in {"off", "transparent", "ai_novasr", "ai_apbwe", "ai_apollo", "ai_sr", "restore_pro", "ultra_clean", "master_ai", "stem_hq", "stem_roformer", "stem_pro", "stem_demucs", "musical_4stem", "dereverb"}:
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

        if smart_rate:
            import auto_router

            resolved_sr = auto_router.resolve_smart_sample_rate(
                source_rate,
                clean,
                output_format,
                sr_wav_path,
                auto_musical_stem,
                demucs_musical,
                is_studio_clean=bool(auto_plan and auto_plan.get("is_studio_clean")),
            )
            if resolved_sr is not None:
                target_rate = resolved_sr
                do_resample = True
                notes_list.append(f"SmartRate({resolved_sr}Hz)")
            else:
                target_rate = None
                do_resample = False

        if normalize and stats is not None:
            eff_lufs = target_lufs
            if eff_lufs == 0.0:
                import auto_router

                eff_lufs, lufs_tag = auto_router.resolve_smart_lufs(stats, auto_plan, eff_route_dur)
                notes_list.append(lufs_tag)
            norm_flt, norm_lim, norm_note = _build_linear_normalize_filter(
                stats, source=source, ffmpeg=ffmpeg, target_lufs=eff_lufs
            )
            if norm_flt:
                filters.append(norm_flt)
                if norm_flt.startswith("loudnorm="):
                    used_loudnorm = True
            if norm_lim:
                need_limiter = True
            if norm_note:
                notes_list.append(norm_note)

        if trim_silence and duration_sec <= 900.0:
            _apply_trim_silence(filters, notes_list, work_source, ffmpeg, duration_sec)

        if ultra_smooth and clean in {"ai", "deep", "hiss", "voice", "vinyl", "restore_pro"}:
            filters.append("anlmdn=s=0.00005:p=0.002:r=0.006")

        if ultra_smooth:
            if "UltraSmooth" not in notes_list:
                notes_list.append("UltraSmooth")

        if info_out is not None and notes_list:
            info_out.append(", ".join(notes_list))

        pre_count = len(filters)

        if do_resample:
            if ultra_smooth:
                import smart_denoise_max

                af_res = smart_denoise_max.build_ultra_smooth_resample_filter(
                    int(target_rate),
                    output_format,
                    detect_soxr_support(ffmpeg),
                    ultra_smooth=True,
                )
            else:
                af_res = (
                    f"aresample={target_rate}:resampler=soxr:precision=24"
                    if detect_soxr_support(ffmpeg)
                    else f"aresample={target_rate}:resampler=swr:filter_size=32:phase_shift=10:kaiser_beta=9"
                )
                if output_format == "flac16":
                    af_res += ":osf=s16:dither_method=triangular_hp"
            filters.append(af_res)
        elif output_format == "flac16":
            eff_rate = source_rate or 48000
            dither_m = "shibata" if (ultra_smooth and eff_rate in (44100, 48000)) else "triangular_hp"
            dither_stage = f"aresample=osf=s16:dither_method={dither_m}"
            if (used_arnndn or used_loudnorm) and source_rate:
                dither_stage = f"aresample={source_rate}:osf=s16:dither_method={dither_m}"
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
                _build_true_peak_limiter(
                    final_rate,
                    output_format,
                    detect_soxr_support(ffmpeg),
                    ultra_smooth=ultra_smooth,
                )
            )

        if clean not in {"off", "transparent"} and not studio_clean_bypass:
            filters.append("asetpts=PTS-STARTPTS,afade=t=in:st=0:d=0.12:curve=cub")
            if duration_sec > 1.0:
                fade_out_st = max(0.2, duration_sec - 0.08)
                filters.append(f"afade=t=out:st={fade_out_st:.3f}:d=0.08:curve=cub")
        elif normalize or do_resample:
            filters.append("asetpts=PTS-STARTPTS,afade=t=in:st=0:d=0.025:curve=cub")

        if auto_fade and duration_sec > 0.2:
            if clean == "off":
                import smart_fade

                if not (normalize or do_resample):
                    filters.append("asetpts=PTS-STARTPTS")
                filters.extend(smart_fade.build_smart_fade_filters(duration_sec))
            if info_out is not None:
                if info_out:
                    info_out[0] = f"{info_out[0]}, AutoFade"
                else:
                    info_out.append("AutoFade")

        warm_mode = (analog_warmth or "").strip().lower()
        need_st = auto_stereo_fix and channels == 2
        need_dc = bool(auto_declip)
        need_hm = bool(auto_dehum)
        need_mb = auto_monobass and channels == 2
        need_wm = warm_mode in ("subtle", "warm", "tape")

        if any((need_st, need_dc, need_hm, need_mb, need_wm)):
            def _chk_st() -> tuple[list[str], str]:
                import smart_stereo
                st_h = smart_stereo.analyze_stereo_health(work_source, ffmpeg=ffmpeg)
                flts = smart_stereo.build_stereo_fix_filters(st_h)
                lbl = f"StereoFix({'+'.join(st_h.get('issues') or [])})" if flts else ""
                return flts, lbl

            def _chk_dc() -> tuple[list[str], str]:
                import smart_declip
                dc_i = smart_declip.detect_hard_clipping(work_source, ffmpeg=ffmpeg)
                flts = smart_declip.build_declip_filters(dc_i)
                lbl = f"DeClip({dc_i['severity']})" if flts else ""
                return flts, lbl

            def _chk_hm() -> tuple[list[str], str]:
                import smart_hum
                hm_i = smart_hum.detect_mains_hum(work_source, ffmpeg=ffmpeg)
                flts = smart_hum.build_hum_notch_filters(hm_i)
                lbl = f"DeHum({hm_i['hum_hz']}Hz)" if flts else ""
                return flts, lbl

            def _chk_mb() -> tuple[list[str], str]:
                import smart_monobass
                mb_i = smart_monobass.analyze_bass_mono_compat(work_source, ffmpeg=ffmpeg)
                flts = smart_monobass.build_linear_mono_guard_filter(mb_i)
                lbl = f"MonoBassGuard({mb_i['verdict']})" if flts else ""
                return flts, lbl

            def _chk_wm() -> tuple[list[str], str]:
                import smart_warmth
                w_i = smart_warmth.detect_digital_harshness(work_source, ffmpeg=ffmpeg)
                flts = smart_warmth.build_warmth_filters(
                    strength=warm_mode,
                    harsh_cut_db=float(w_i.get("suggested_cut_db") or 0.0),
                )
                lbl = f"Warmth({warm_mode})" if flts else ""
                return flts, lbl

            def _add_note(lbl: str) -> None:
                if info_out is not None and lbl:
                    if info_out:
                        info_out[0] = f"{info_out[0]}, {lbl}"
                    else:
                        info_out.append(lbl)

            with ThreadPoolExecutor(max_workers=5) as pre_ex:
                f_st = pre_ex.submit(_chk_st) if need_st else None
                f_dc = pre_ex.submit(_chk_dc) if need_dc else None
                f_hm = pre_ex.submit(_chk_hm) if need_hm else None
                f_mb = pre_ex.submit(_chk_mb) if need_mb else None
                f_wm = pre_ex.submit(_chk_wm) if need_wm else None

            if f_st is not None:
                try:
                    flts, lbl = f_st.result()
                    if flts:
                        filters.extend(flts)
                        _add_note(lbl)
                except Exception:
                    pass
            if f_dc is not None:
                try:
                    flts, lbl = f_dc.result()
                    if flts:
                        filters = flts + filters
                        _add_note(lbl)
                except Exception:
                    pass
            if f_hm is not None:
                try:
                    flts, lbl = f_hm.result()
                    if flts:
                        filters.extend(flts)
                        _add_note(lbl)
                except Exception:
                    pass
            if podcast_polish:
                try:
                    import smart_podcast
                    filters.extend(smart_podcast.build_podcast_polish_filters())
                    _add_note("PodcastPolish")
                except Exception:
                    pass
            if f_mb is not None:
                try:
                    flts, lbl = f_mb.result()
                    if flts:
                        filters.extend(flts)
                        _add_note(lbl)
                except Exception:
                    pass
            if f_wm is not None:
                try:
                    flts, lbl = f_wm.result()
                    if flts:
                        filters.extend(flts)
                        _add_note(lbl)
                except Exception:
                    pass
        elif podcast_polish:
            try:
                import smart_podcast
                filters.extend(smart_podcast.build_podcast_polish_filters())
                if info_out is not None:
                    if info_out:
                        info_out[0] = f"{info_out[0]}, PodcastPolish"
                    else:
                        info_out.append("PodcastPolish")
            except Exception:
                pass

        if used_loudnorm and output_format in {"flac16", "flac24"}:
            filters.append("asetnsamples=n=4096:p=0")

        cmd = [
            ffmpeg, "-hide_banner", "-nostdin", "-nostats", "-progress", "pipe:1",
            "-threads", "0", "-filter_threads", str(max(4, (os.cpu_count() or 4) - 1)),
            "-y" if overwrite else "-n",
            "-i", str(work_source),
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
                if sr_is_apbwe:
                    hi_chain = _compute_apbwe_shaped_hi_chain(
                        source,
                        stem_air_wav,
                        xover_hz=xover_hz,
                        duration_sec=duration_sec,
                        bright_extra_db=0.5 if musical_cfg.get("is_bright_mix") else 0.0,
                    )
                else:
                    hi_chain = _compute_apbwe_shaped_hi_chain(
                        source,
                        stem_air_wav,
                        xover_hz=xover_hz,
                        duration_sec=duration_sec,
                        bright_extra_db=0.5 if musical_cfg.get("is_bright_mix") else 0.0,
                        is_novasr=True,
                    )
                if channels == 2:
                    post_stereo_graph = (
                        f"[stem_pre]acrossover=split={mb_hz}:order=4th[m_sub][m_top];"
                        "[m_sub]pan=stereo|c0=0.5*c0+0.5*c1|c1=0.5*c0+0.5*c1[m_subm];"
                        f"[m_top]stereotools=mlev=1:slev={slev:.2f}[m_topw];"
                        "[m_subm][m_topw]amix=inputs=2:normalize=0:duration=first[stem_mix];"
                    )
                else:
                    post_stereo_graph = "[stem_pre]anull[stem_mix];"
                fc_stem = (
                    f"[1:a:0]{voc_pre_chain}[voc_pre];"
                    f"{voc_ir_graph};"
                    "[2:a:0]aresample=48000,highpass=f=28:poles=2[inst_pre];"
                    f"{inst_ir_graph};"
                    "[inst_sp]anull[inst_p];"
                    f"[voc_p][inst_p]amix=inputs=2:normalize=0:duration=first,{lo_chain}[stem_base];"
                    f"[{air_idx}:a:0]{hi_chain}[air_hi];"
                    "[stem_base][air_hi]amix=inputs=2:normalize=0:duration=first[stem_pre];"
                    f"{post_stereo_graph}"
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
                hi_chain = _compute_apbwe_shaped_hi_chain(
                    source,
                    stem_air_wav,
                    xover_hz=xover_hz,
                    duration_sec=duration_sec,
                    is_novasr=True,
                )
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
                if sr_is_apbwe:
                    hi_chain = _compute_apbwe_shaped_hi_chain(
                        source,
                        stem_air_wav,
                        xover_hz=xover_hz,
                        duration_sec=duration_sec,
                        bright_extra_db=0.5 if musical_cfg.get("is_bright_mix") else 0.0,
                    )
                else:
                    hi_chain = _compute_apbwe_shaped_hi_chain(
                        source,
                        stem_air_wav,
                        xover_hz=xover_hz,
                        duration_sec=duration_sec,
                        bright_extra_db=0.5 if musical_cfg.get("is_bright_mix") else 0.0,
                        is_novasr=True,
                    )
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
                if sr_is_apbwe:
                    hi_chain = _compute_apbwe_shaped_hi_chain(
                        sr_wav_path,
                        stem_air_wav,
                        xover_hz=xover_hz,
                        duration_sec=duration_sec,
                        bright_extra_db=0.5 if (musical_cfg and musical_cfg.get("is_bright_mix")) else 0.0,
                    )
                else:
                    hi_chain = _compute_apbwe_shaped_hi_chain(
                        sr_wav_path,
                        stem_air_wav,
                        xover_hz=xover_hz,
                        duration_sec=duration_sec,
                        bright_extra_db=0.5 if (musical_cfg and musical_cfg.get("is_bright_mix")) else 0.0,
                        is_novasr=True,
                    )
                fc_base = (
                    f"[1:a:0]highpass=f=20:poles=2,{lo_chain}[lo];"
                    f"[2:a:0]{hi_chain}[hi];"
                    "[lo][hi]amix=inputs=2:normalize=0:duration=first[sr_out]"
                )
            elif sr_use_fir_crossover:
                xover_hz = _select_sr_xover_hz(stats, source, duration_sec)
                lo_chain = _build_sr_lo_chain(xover_hz)
                if sr_is_apbwe:
                    hi_chain = _compute_apbwe_shaped_hi_chain(
                        source,
                        sr_wav_path,
                        xover_hz=xover_hz,
                        duration_sec=duration_sec,
                        bright_extra_db=0.5 if (musical_cfg and musical_cfg.get("is_bright_mix")) else 0.0,
                    )
                else:
                    hi_chain = _compute_apbwe_shaped_hi_chain(
                        source,
                        sr_wav_path,
                        xover_hz=xover_hz,
                        duration_sec=duration_sec,
                        bright_extra_db=0.5 if (musical_cfg and musical_cfg.get("is_bright_mix")) else 0.0,
                        is_novasr=True,
                    )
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

        def _append_extra_input(in_path: Path) -> int:
            last_i = max(idx for idx, tok in enumerate(cmd) if tok == "-i")
            in_idx = sum(1 for tok in cmd if tok == "-i")
            cmd[last_i + 2 : last_i + 2] = ["-i", str(in_path)]
            return in_idx

        if work_source != source:
            meta_in_idx = _append_extra_input(source)
            cover_src_idx = meta_in_idx
        else:
            meta_in_idx = 0
            cover_src_idx = 0

        cmd += ["-map_metadata", str(meta_in_idx)]
        if clean == "auto":
            try:
                import smart_meta

                inferred_tags = smart_meta.infer_clean_tags(source)
                for mk, mv in inferred_tags.items():
                    cmd += ["-metadata", f"{mk}={mv}"]
            except Exception:
                pass
        if fix_tags:
            try:
                import smart_tagfix

                raw_tags = info.get("tags") if isinstance(info.get("tags"), dict) else None
                fixed_tags = smart_tagfix.normalize_track_metadata(source, raw_tags=raw_tags)
                for mk, mv in fixed_tags.items():
                    cmd += ["-metadata", f"{mk}={mv}"]
                if fixed_tags and info_out is not None:
                    if info_out:
                        info_out[0] = f"{info_out[0]}, FixTags"
                    else:
                        info_out.append("FixTags")
            except Exception:
                pass
        if auto_mood_tag:
            try:
                import smart_mood

                mood_res = smart_mood.classify_track_mood(source, ffmpeg=ffmpeg)
                cmd += ["-metadata", f"GENRE={mood_res['genre']}", "-metadata", f"MOOD={mood_res['mood']}"]
                if info_out is not None:
                    m_lbl = f"Mood({mood_res['genre']}/{mood_res['mood']})"
                    if info_out:
                        info_out[0] = f"{info_out[0]}, {m_lbl}"
                    else:
                        info_out.append(m_lbl)
            except Exception:
                pass
        if auto_bpm_key:
            try:
                import smart_dj

                dj = smart_dj.analyze_bpm_and_key(source, max_sec=60.0)
                dj_parts: list[str] = []
                if float(dj.get("bpm", 0.0) or 0.0) > 0.0:
                    bpm_s = f"{float(dj['bpm']):.0f}"
                    cmd += ["-metadata", f"BPM={bpm_s}"]
                    dj_parts.append(f"{bpm_s}BPM")
                if dj.get("camelot") and float(dj.get("key_confidence", 0.0) or 0.0) >= 0.45:
                    cam = str(dj["camelot"])
                    cmd += ["-metadata", f"INITIALKEY={cam}"]
                    dj_parts.append(cam)
                if dj_parts and info_out is not None:
                    dj_tag = f"DJ({'/'.join(dj_parts)})"
                    if info_out:
                        info_out[0] = f"{info_out[0]}, {dj_tag}"
                    else:
                        info_out.append(dj_tag)
            except Exception:
                pass
        if auto_lyrics and output_format in ("flac16", "flac24", "alac", "m4a", "opus"):
            try:
                import lrc_packager

                _meta_lrc, synced_lrc, plain_lrc, _rec_lrc = lrc_packager.prefetch_track_lyrics(source)
                lrc_txt = (synced_lrc or plain_lrc or "").strip()
                if lrc_txt:
                    cmd += ["-metadata", f"LYRICS={lrc_txt}"]
                    if info_out is not None:
                        if info_out:
                            info_out[0] = f"{info_out[0]}, AutoLyrics"
                        else:
                            info_out.append("AutoLyrics")
            except Exception:
                pass
        if not normalize and stats is not None and output_format in ("flac16", "flac24"):
            cmd += _build_replaygain_metadata_args(
                float(stats.get("integrated_lufs", -99.0)),
                float(stats.get("true_peak_db", -99.0)),
            )
        sidecar_cover: Path | None = None
        if output_format not in ("opus", "wav24") and not info.get("has_cover"):
            try:
                import yt_download

                sidecar_cover = yt_download.find_sidecar_cover(source)
            except Exception:
                sidecar_cover = None
            if sidecar_cover is None and auto_cover:
                try:
                    import smart_cover
                    import smart_meta

                    tags_in = smart_meta.infer_clean_tags(source)
                    if temp_ctx is None:
                        temp_ctx = tempfile.TemporaryDirectory(prefix="autocov_")
                    cov_dest = Path(temp_ctx.name) / "auto_cover.jpg"
                    fetched_cov = smart_cover.fetch_itunes_cover(
                        tags_in.get("artist", ""),
                        tags_in.get("title", ""),
                        cov_dest,
                    )
                    if fetched_cov is not None:
                        sidecar_cover = fetched_cov
                        if info_out is not None:
                            if info_out:
                                info_out[0] = f"{info_out[0]}, AutoCover"
                            else:
                                info_out.append("AutoCover")
                except Exception:
                    pass
        if output_format not in ("opus", "wav24") and info.get("has_cover"):
            cmd += ["-map", f"{cover_src_idx}:v:0", "-c:v", "copy", "-disposition:v:0", "attached_pic"]
        elif output_format not in ("opus", "wav24") and sidecar_cover is not None:
            cover_in_idx = _append_extra_input(sidecar_cover)
            cmd += ["-map", f"{cover_in_idx}:v:0", "-c:v", "copy", "-disposition:v:0", "attached_pic"]
        else:
            cmd += ["-vn"]
        if do_resample:
            cmd += ["-ar", str(target_rate)]
        elif sr_wav_path is not None or auto_musical_stem or demucs_musical:
            cmd += ["-ar", "48000"]

        flac_lvl = str(max(0, min(8, int(os.environ.get("AUDIO_FLAC_COMPRESSION_LEVEL", "1") or "1"))))
        if output_format == "flac16":
            cmd += ["-c:a", "flac", "-compression_level", flac_lvl, "-sample_fmt", "s16"]
        elif output_format == "flac24":
            cmd += ["-c:a", "flac", "-compression_level", flac_lvl, "-sample_fmt", "s32", "-bits_per_raw_sample", "24"]
        elif output_format == "alac":
            cmd += ["-c:a", "alac"]
        elif output_format == "wav24":
            cmd += ["-c:a", "pcm_s24le"]
        elif output_format == "m4a":
            cmd += ["-c:a", "aac", "-b:a", "256k"]
        elif output_format == "opus":
            cmd += ["-c:a", "libopus", "-b:a", "192k", "-vbr", "on", "-compression_level", "10"]

        stage_dest = dest.with_name(f"{dest.stem}.part{dest.suffix}")
        stage_dest.unlink(missing_ok=True)
        cmd.append(str(stage_dest))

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
            try:
                if proc.stdout is not None:
                    proc.stdout.close()
            except Exception:
                pass
            try:
                if proc.stderr is not None:
                    proc.stderr.close()
            except Exception:
                pass
            if proc_registry is not None:
                if proc_lock is not None:
                    with proc_lock:
                        if proc in proc_registry:
                            proc_registry.remove(proc)
                elif proc in proc_registry:
                    proc_registry.remove(proc)

        if cancel_event and cancel_event.is_set():
            stage_dest.unlink(missing_ok=True)
            raise InterruptedError("Đã hủy")

        if proc.returncode:
            stage_dest.unlink(missing_ok=True)
            message = "".join(stderr_chunks).strip()
            raise RuntimeError(message or "FFmpeg xử lý thất bại")

        if stage_dest.suffix.lower() == ".flac" and stage_dest.is_file() and stage_dest.stat().st_size <= 250 * 1024 * 1024:
            ok_flac, flac_msg = verify_flac_integrity(stage_dest)
            if not ok_flac:
                stage_dest.unlink(missing_ok=True)
                raise RuntimeError(f"Tệp FLAC xuất bị lỗi stream: {flac_msg}")

        stage_dest.replace(dest)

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
        mos_fut = None
        qa_fut = None
        if info_out is not None and (clean != "off" or run_qa):
            with ThreadPoolExecutor(max_workers=2) as qa_ex:
                if clean != "off":
                    def _run_mos() -> Any:
                        import ai_quality
                        if ai_quality.is_available():
                            return ai_quality.score_audio(dest, max_windows=2)
                        return None
                    mos_fut = qa_ex.submit(_run_mos)
                if run_qa:
                    def _run_audit() -> Any:
                        import audio_qa
                        return audio_qa.audit_upsample_pair(
                            source,
                            dest,
                            before_stats=stats,
                            skip_after_flac_verify=(dest.suffix.lower() == ".flac" and dest.stat().st_size <= 250 * 1024 * 1024),
                            skip_after_dnsmos=(mos_fut is not None),
                        )
                    qa_fut = qa_ex.submit(_run_audit)
                if mos_fut is not None:
                    try:
                        q = mos_fut.result()
                        if q:
                            q_str = f"MOS={q['ovr']:.2f}(S{q['sig']:.1f}/B{q['bak']:.1f})"
                            if info_out:
                                info_out[0] = f"{info_out[0]}, {q_str}"
                            else:
                                info_out.append(q_str)
                    except Exception:
                        pass
        if qa_fut is not None and info_out is not None:
            try:
                import audio_qa

                pair = qa_fut.result()
                spectral_diff = pair.get("diff", {}).get("spectral")
                dr14_delta = float(pair.get("diff", {}).get("dr14_delta", 0.0) or 0.0)
                phase_delta = float(pair.get("diff", {}).get("phase_delta", 0.0) or 0.0)
                before_phase = float(pair.get("before", {}).get("phase_corr", 1.0) or 1.0)
                after_phase = float(pair.get("after", {}).get("phase_corr", 1.0) or 1.0)
                dynamic_guard = dr14_delta <= -3.0
                phase_guard = before_phase > 0.35 and after_phase < 0.15 and phase_delta <= -0.35
                guard_reasons: list[str] = []
                if spectral_diff:
                    spec_tag = (
                        f"SpectrumΔ({float(spectral_diff.get('max_abs_db', 0.0)):.1f}dB/"
                        f"{spectral_diff.get('severity', 'unknown')})"
                    )
                    if spectral_diff.get("overprocessed"):
                        guard_reasons.append("spectrum")
                        spec_tag += "+Guard"
                    if info_out:
                        info_out[0] = f"{info_out[0]}, {spec_tag}"
                    else:
                        info_out.append(spec_tag)
                if dynamic_guard:
                    guard_reasons.append("DR")
                if phase_guard:
                    guard_reasons.append("phase")
                if guard_reasons:
                    guard_tag = f"QualityGuard({'+'.join(guard_reasons)})"
                    if info_out:
                        info_out[0] = f"{info_out[0]}, {guard_tag}"
                    else:
                        info_out.append(guard_tag)
                    can_fallback = bool(
                        clean == "auto"
                        and spectral_fallback
                        and bool(guard_reasons)
                        and not normalize
                        and not do_resample
                        and reference is None
                        and not package_rar
                        and not companion_format
                        and not export_stems
                        and not auto_quarantine
                    )
                    if can_fallback:
                        backup = dest.with_name(f".{dest.name}.spectral_backup")
                        backup.unlink(missing_ok=True)
                        dest.replace(backup)
                        fallback_notes: list[str] = []
                        try:
                            fallback_dest = upsample_to_flac(
                                source,
                                output_dir,
                                sample_rate,
                                overwrite,
                                "transparent",
                                normalize,
                                fallback_notes,
                                output_format,
                                cancel_event=cancel_event,
                                proc_registry=proc_registry,
                                proc_lock=proc_lock,
                                progress_cb=progress_cb,
                                skip_existing=False,
                                export_stems=False,
                                ai_shifts=ai_shifts,
                                reference=reference,
                                package_rar=False,
                                target_lufs=target_lufs,
                                trim_silence=trim_silence,
                                run_qa=run_qa,
                                smart_organize=smart_organize,
                                auto_cover=auto_cover,
                                auto_bpm_key=auto_bpm_key,
                                companion_format="",
                                auto_lyrics=auto_lyrics,
                                name_template=name_template,
                                auto_quarantine=False,
                                auto_fade=auto_fade,
                                fix_tags=fix_tags,
                                auto_stereo_fix=auto_stereo_fix,
                                auto_mood_tag=auto_mood_tag,
                                podcast_polish=podcast_polish,
                                auto_dehum=auto_dehum,
                                auto_declip=auto_declip,
                                auto_monobass=auto_monobass,
                                analog_warmth=analog_warmth,
                                ultra_smooth=ultra_smooth,
                                routing_duration_sec=routing_duration_sec,
                                spectral_fallback=False,
                            )
                            if fallback_dest is not None and fallback_dest.is_file():
                                backup.unlink(missing_ok=True)
                                info_out.clear()
                                info_out.extend(fallback_notes)
                                if info_out:
                                    info_out[0] = f"{info_out[0]}, QualityFallback(auto->transparent)"
                                else:
                                    info_out.append("QualityFallback(auto->transparent)")
                                return fallback_dest
                        except Exception:
                            pass
                        if backup.is_file() and not dest.is_file():
                            backup.replace(dest)
                        if info_out:
                            info_out[0] = f"{info_out[0]}, QualityFallbackFailed"
                        else:
                            info_out.append("QualityFallbackFailed")
                need_peak_heal = pair["after"]["clipped_samples"] > 0 or pair["after"]["true_peak_db"] > -0.8
                phase_after = float(pair["after"].get("phase_corr", 1.0))
                need_phase_heal = channels == 2 and phase_after < 0.15
                if need_peak_heal or need_phase_heal:
                    heal_filters: list[str] = []
                    heal_tags: list[str] = []
                    if need_phase_heal:
                        if phase_after < -0.25:
                            heal_filters.append("aeval='val(0)|-val(1)'")
                            heal_tags.append("PhaseInv")
                        else:
                            heal_filters.append("stereotools=mlev=1:slev=0.65")
                            heal_tags.append("PhaseWidth")
                    if need_peak_heal:
                        heal_filters.append("volume=-1.5dB,alimiter=limit=0.832:attack=1.5:release=50:level=disabled")
                        heal_tags.append("TP")
                    heal_tmp = dest.with_name(f"._heal_{dest.name}")
                    heal_cmd = [
                        ffmpeg, "-hide_banner", "-nostdin", "-y", "-v", "error",
                        "-i", str(dest),
                        "-map", "0:a:0",
                        "-af", ",".join(heal_filters),
                        "-map_metadata", "0",
                    ]
                    if output_format not in ("opus", "wav24") and pair["after"].get("has_cover"):
                        heal_cmd += ["-map", "0:v:0", "-c:v", "copy", "-disposition:v:0", "attached_pic"]
                    else:
                        heal_cmd += ["-vn"]
                    if output_format == "flac16":
                        heal_cmd += ["-c:a", "flac", "-compression_level", "1", "-sample_fmt", "s16"]
                    elif output_format == "flac24":
                        heal_cmd += ["-c:a", "flac", "-compression_level", "1", "-sample_fmt", "s32", "-bits_per_raw_sample", "24"]
                    elif output_format == "alac":
                        heal_cmd += ["-c:a", "alac"]
                    elif output_format == "wav24":
                        heal_cmd += ["-c:a", "pcm_s24le"]
                    elif output_format == "m4a":
                        heal_cmd += ["-c:a", "aac", "-b:a", "256k"]
                    elif output_format == "opus":
                        heal_cmd += ["-c:a", "libopus", "-b:a", "192k", "-vbr", "on", "-compression_level", "10"]
                    heal_cmd.append(str(heal_tmp))
                    h_res = subprocess.run(heal_cmd, capture_output=True, creationflags=_SUBPROCESS_FLAGS)
                    if h_res.returncode == 0 and heal_tmp.is_file() and heal_tmp.stat().st_size > 0:
                        heal_tmp.replace(dest)
                        pair = audio_qa.audit_upsample_pair(source, dest)
                        tag_txt = f"SelfHeal({'+'.join(heal_tags)})"
                        if info_out:
                            info_out[0] = f"{info_out[0]} | {tag_txt}"
                        else:
                            info_out.append(tag_txt)
                    else:
                        heal_tmp.unlink(missing_ok=True)
                badge = audio_qa.format_qa_badge(pair["after"])
                if info_out:
                    info_out[0] = f"{info_out[0]} | {badge}"
                else:
                    info_out.append(badge)
                if auto_quarantine and "QA:FAIL" in badge:
                    import smart_quarantine

                    q_dest = smart_quarantine.quarantine_failed_output(
                        dest,
                        reason=badge,
                        root_dir=output_dir or dest.parent,
                    )
                    if info_out:
                        info_out[0] = f"{info_out[0]} | Quarantined"
                    else:
                        info_out.append("Quarantined")
                    if lrc_ex is not None:
                        lrc_ex.shutdown(wait=False)
                    return q_dest
            except Exception:
                pass
        comp_fmt = (companion_format or "").strip().lower()
        if comp_fmt in ("m4a", "opus", "mp3"):
            import smart_export

            comp_path = smart_export.transcode_companion_copy(
                dest, comp_fmt, ffmpeg=ffmpeg, overwrite=overwrite
            )
            if comp_path is not None and info_out is not None:
                comp_tag = f"+{comp_fmt.upper()}"
                if info_out:
                    info_out[0] = f"{info_out[0]} | {comp_tag}"
                else:
                    info_out.append(comp_tag)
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
            voc_for_lrc = stem_paths[0] if stem_paths is not None else (demucs_paths["vocals"] if demucs_paths is not None else None)
            rar_path, pkg_note = lrc_packager.package_track_to_rar(
                dest, dest.parent, source_path=source, vocal_path=voc_for_lrc, overwrite=overwrite, prefetched=prefetched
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


def upsample_with_smart_retry(
    source: Path,
    output_dir: Path | None = None,
    sample_rate: int | None = 48000,
    overwrite: bool = False,
    clean: str = "off",
    normalize: bool = False,
    info_out: list[str] | None = None,
    output_format: str = "flac16",
    *,
    smart_retry: bool = True,
    **kwargs: Any,
) -> Path | None:
    """Run upsample_to_flac and automatically fall back to a lighter mode on AI/GPU runtime failure."""
    try:
        return upsample_to_flac(
            source,
            output_dir,
            sample_rate,
            overwrite,
            clean,
            normalize,
            info_out,
            output_format,
            **kwargs,
        )
    except (InterruptedError, FileNotFoundError, FileExistsError, ValueError):
        raise
    except OSError as exc:
        if "Không đủ dung lượng" in str(exc) or not smart_retry:
            raise
    except Exception:
        if not smart_retry:
            raise

    fallback_clean = ""
    if clean not in ("off", "auto", "music", "dj"):
        fallback_clean = "auto"
    elif clean == "auto":
        fallback_clean = "music"
    else:
        raise

    for mod_name, fn_name in (
        ("ai_stem", "release_mdx_session"),
        ("ai_sr", "release_sessions"),
        ("ai_apollo", "clear_apollo_cache"),
    ):
        try:
            mod = __import__(mod_name)
            fn = getattr(mod, fn_name, None)
            if callable(fn):
                fn()
        except Exception:
            pass
    import gc

    gc.collect()

    if info_out is not None:
        info_out.clear()
    out_p = upsample_to_flac(
        source,
        output_dir,
        sample_rate,
        overwrite,
        fallback_clean,
        normalize,
        info_out,
        output_format,
        **kwargs,
    )
    if out_p is not None and info_out is not None:
        tag = f"AutoRetryFallback({fallback_clean})"
        if info_out:
            info_out[0] = f"{info_out[0]}, {tag}"
        else:
            info_out.append(tag)
    return out_p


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
        flac_lvl = str(max(0, min(8, int(os.environ.get("AUDIO_FLAC_COMPRESSION_LEVEL", "1") or "1"))))
        if output_format == "flac16":
            cmd += ["-c:a", "flac", "-compression_level", flac_lvl, "-sample_fmt", "s16"]
        elif output_format == "flac24":
            cmd += ["-c:a", "flac", "-compression_level", flac_lvl, "-sample_fmt", "s32", "-bits_per_raw_sample", "24"]
        elif output_format == "alac":
            cmd += ["-c:a", "alac"]
        elif output_format == "wav24":
            cmd += ["-c:a", "pcm_s24le"]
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
    """Limit concurrent workers to 1 for heavy AI/GPU modes or low available RAM."""
    if clean in {"auto", "master_ai", "stem_hq", "stem_roformer", "stem_pro", "stem_demucs", "musical_4stem", "restore_pro", "ai_novasr", "ai_apbwe", "ai_apollo", "ai_sr", "dereverb"}:
        return 1
    try:
        import smart_system

        avail_gb = smart_system.get_available_ram_gb()
        if avail_gb is not None and avail_gb < 4.0:
            return 1
    except Exception:
        pass
    return min(4, os.cpu_count() or 1)


def _build_replaygain_metadata_args(lufs: float, true_peak_db: float) -> list[str]:
    """Return ReplayGain 2.0 (-18 LUFS ref) FFmpeg metadata flags for non-destructive FLAC playback."""
    if not (math.isfinite(lufs) and -60.0 < lufs < 0.0 and math.isfinite(true_peak_db) and -90.0 < true_peak_db < 12.0):
        return []
    rg_gain = max(-24.0, min(24.0, -18.0 - lufs))
    rg_peak = max(0.0, min(4.0, 10.0 ** (true_peak_db / 20.0)))
    return [
        "-metadata", f"REPLAYGAIN_TRACK_GAIN={rg_gain:+.2f} dB",
        "-metadata", f"REPLAYGAIN_TRACK_PEAK={rg_peak:.6f}",
    ]


def apply_album_replaygain(paths: Iterable[Path]) -> tuple[int, str]:
    """Compute & write REPLAYGAIN_ALBUM_GAIN / PEAK across >= 2 FLAC files without re-encoding."""
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        return 0, "Thiếu FFmpeg"
    flacs = [Path(p) for p in paths if Path(p).is_file() and Path(p).suffix.lower() == ".flac"]
    if len(flacs) < 2:
        return 0, "Cần >= 2 tệp FLAC để tính ReplayGain Album."

    energies: list[float] = []
    peaks: list[float] = []
    for p in flacs:
        try:
            st = analyze_signal(p)
            lufs = float(st.get("integrated_lufs", -99.0))
            tp = float(st.get("true_peak_db", -99.0))
            if math.isfinite(lufs) and -60.0 < lufs < 0.0:
                energies.append(10.0 ** (lufs / 10.0))
            if math.isfinite(tp) and -90.0 < tp < 12.0:
                peaks.append(10.0 ** (tp / 20.0))
        except Exception:
            pass

    if not energies or not peaks:
        return 0, "Không đo được LUFS/Peak cho Album ReplayGain."

    album_lufs = 10.0 * math.log10(sum(energies) / float(len(energies)))
    album_gain = max(-24.0, min(24.0, -18.0 - album_lufs))
    album_peak = max(0.0, min(4.0, max(peaks)))
    updated = 0
    for p in flacs:
        tmp_p = p.with_name(f"._rg_{p.name}")
        cmd = [
            ffmpeg, "-hide_banner", "-nostdin", "-y", "-v", "error",
            "-i", str(p), "-map", "0", "-c", "copy", "-map_metadata", "0",
            "-metadata", f"REPLAYGAIN_ALBUM_GAIN={album_gain:+.2f} dB",
            "-metadata", f"REPLAYGAIN_ALBUM_PEAK={album_peak:.6f}",
            str(tmp_p),
        ]
        res = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", creationflags=_SUBPROCESS_FLAGS)
        if res.returncode == 0 and tmp_p.is_file() and tmp_p.stat().st_size > 0:
            tmp_p.replace(p)
            updated += 1
        else:
            tmp_p.unlink(missing_ok=True)
    return updated, f"Album RG ({updated}/{len(flacs)} FLAC): {album_gain:+.2f} dB, peak={album_peak:.6f}"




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


