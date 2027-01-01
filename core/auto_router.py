"""Smart Auto-Router & Preset Advisor driven by codec, signal metrics, and YAMNet tags."""

from __future__ import annotations

from pathlib import Path
import sys
from typing import Any

_CORE_DIR = str(Path(__file__).resolve().parent)
if _CORE_DIR not in sys.path:
    sys.path.insert(0, _CORE_DIR)

_LOSSLESS_CODECS = frozenset({"flac", "pcm_s16le", "pcm_s24le", "pcm_s32le", "pcm_f32le", "alac", "wavpack", "ape"})
_LOW_BITRATE_LIMITS: dict[str, int] = {
    "mp3": 160000,
    "aac": 128000,
    "wmav2": 128000,
    "vorbis": 128000,
    "opus": 96000,
}


def compute_auto_plan(
    info: dict[str, Any],
    stats: dict[str, Any],
    duration_sec: float,
    channels: int,
) -> dict[str, Any]:
    """Compute an intelligent, content-aware processing plan for auto mode."""
    codec = str(info.get("codec", "") or "").lower()
    bitrate = int(info.get("bit_rate", 0) or 0)
    sample_rate = int(info.get("sample_rate", 0) or 0)
    hf_cutoff = bool(stats.get("hf_cutoff")) and not (
        sample_rate >= 88200 and float(stats.get("hf_cliff_db", 0.0)) < 24.0
    )
    tp_db = float(stats.get("true_peak_db", -1.0))
    noise_hi = float(stats.get("noise_hi_db", -60.0))
    clipped = int(stats.get("clipped_samples", 0) or 0)

    is_classical = bool(stats.get("is_classical_tag"))
    is_speech = bool(stats.get("is_noisy_speech") or stats.get("is_speech_tag"))
    is_instrumental = bool(stats.get("is_instrumental_only"))
    is_live = bool(stats.get("is_live_recording"))
    genre_hint = str(stats.get("genre_hint", "music") or "music")

    is_lossless = codec in _LOSSLESS_CODECS or codec.startswith("pcm_")
    is_studio_clean = bool(
        is_lossless
        and sample_rate >= 48000
        and not hf_cutoff
        and tp_db <= -0.5
        and clipped == 0
        and noise_hi < -50.0
    )

    use_apollo = bool(
        not is_studio_clean
        and not is_speech
        and not is_classical
        and duration_sec <= 600.0
        and codec in _LOW_BITRATE_LIMITS
        and 0 < bitrate <= _LOW_BITRATE_LIMITS[codec]
    )

    use_dereverb = bool(
        is_live
        and not is_studio_clean
        and not is_classical
        and duration_sec <= 600.0
    )

    skip_vocal_stems = bool(is_studio_clean or is_instrumental or is_speech or is_classical)

    genre_eq_filters: list[str] = []
    if not is_studio_clean and not is_classical and not is_speech:
        if genre_hint in {"electronic", "hiphop"}:
            genre_eq_filters = ["equalizer=f=55:t=q:w=1.2:g=0.6", "equalizer=f=240:t=q:w=1.4:g=-0.5"]
        elif genre_hint == "rock":
            genre_eq_filters = ["equalizer=f=3200:t=q:w=1.8:g=-1.0"]
        elif genre_hint in {"pop", "vocal"}:
            genre_eq_filters = ["equalizer=f=3500:t=q:w=1.5:g=0.5"]

    is_fake_lossless = bool(
        is_lossless
        and hf_cutoff
        and float(stats.get("hf_cliff_db", 0.0) or 0.0) >= 18.0
        and 0 < int(stats.get("hf_cutoff_hz", 0) or 0) <= 20000
    )

    noise_score = float(stats.get("noise_hi_db", -60.0) or -60.0)
    crest_db = float(stats.get("crest_db", 10.0) or 10.0)
    processing_level = "balanced"
    if is_studio_clean or is_classical or is_speech:
        processing_level = "light"
    elif (
        is_fake_lossless
        or use_apollo
        or clipped > 0
        or noise_score > -38.0
        or crest_db > 24.0
    ):
        processing_level = "strong"

    tags: list[str] = []
    if is_studio_clean:
        tags.append("StudioClean")
    else:
        tags.append(genre_hint)
        if is_fake_lossless:
            tags.append("FakeLossless->AI")
        if use_apollo:
            tags.append("Apollo")
        if use_dereverb:
            tags.append("live+DeRev")
        if is_instrumental:
            tags.append("NoVocalStem")

    return {
        "is_studio_clean": is_studio_clean,
        "is_fake_lossless": is_fake_lossless,
        "use_apollo": use_apollo,
        "use_dereverb": use_dereverb,
        "skip_vocal_stems": skip_vocal_stems,
        "is_instrumental": is_instrumental,
        "is_live": is_live,
        "genre_hint": genre_hint,
        "genre_eq_filters": genre_eq_filters,
        "processing_level": processing_level,
        "summary_tag": f"Smart[{'|'.join(tags)}]",
    }


def recommend_preset_for_files(paths: list[Path], has_yt_urls: bool = False) -> tuple[str, str]:
    """Inspect queued files / YouTube URLs and return (preset_key, explanation)."""
    if not paths and has_yt_urls:
        return (
            "yt_single",
            "Gợi ý 'YouTube / Nhạc lẻ': phát hiện link YouTube, tối ưu tải gốc + Auto AI + ảnh bìa 4K + Auto-QA.",
        )
    if not paths:
        return (
            "smart_auto",
            "Gợi ý mặc định 'Tự động Toàn diện': tự tối ưu Rate, LUFS, lọc tên, tải bìa HD & Auto-QA.",
        )

    from audio_metrics import analyze_signal, inspect_audio

    sample = paths[0]
    info = inspect_audio(sample)
    dur = float(info.get("duration", 0.0) or 0.0)
    ch = int(info.get("channels", 2) or 2)
    codec = str(info.get("codec", "") or "").lower()
    sr = int(info.get("sample_rate", 0) or 0)
    br = int(info.get("bit_rate", 0) or 0)
    stats = analyze_signal(sample, duration=dur, channels=ch)

    if stats.get("is_noisy_speech") or stats.get("is_speech_tag") or (ch == 1 and 0 < br <= 128000):
        return (
            "podcast_voice",
            "Gợi ý 'Giọng nói / Podcast': phát hiện giọng nói/thoại, dùng De-Reverb + DFNet3 48k & chuẩn -16 LUFS.",
        )

    if dur > 900.0:
        return (
            "dj_mixset",
            f"Gợi ý 'DJ Set / Mixset': bài dài {dur / 60:.1f} phút, dùng streaming tiết kiệm RAM & chuẩn -11 LUFS.",
        )

    is_lossless = codec in _LOSSLESS_CODECS or codec.startswith("pcm_")
    if is_lossless and len(paths) >= 2 and (stats.get("is_classical_tag") or float(stats.get("plr_db", 0.0)) >= 11.0):
        return (
            "album_hifi",
            f"Gợi ý 'Album Audiophile': phát hiện {len(paths)} tệp lossless độ động cao (DR tốt), giữ 100% độ động + ReplayGain Album.",
        )

    if codec == "mp3" or (0 < br <= 256000 and not is_lossless):
        kbps = br // 1000 if br else 0
        return (
            "mp3_restore",
            f"Gợi ý 'MP3 Cũ -> Hi-Res': nguồn {codec.upper()} {kbps} kbps có suy hao nén, dùng Apollo + 2x Shift.",
        )

    if sr > 0 and sr <= 44100 and bool(stats.get("hf_cutoff")):
        return (
            "master_studio",
            f"Gợi ý 'Master AI Phòng Thu': nguồn {sr} Hz bị cắt dải cao, tối ưu tách kép + phục chế toàn diện.",
        )

    return (
        "smart_auto",
        f"Gợi ý 'Tự động Toàn diện': nguồn {codec.upper()} {sr} Hz, tự chọn Rate/LUFS tối ưu & Auto-QA.",
    )


def resolve_smart_lufs(
    stats: dict[str, Any] | None,
    auto_plan: dict[str, Any] | None,
    duration_sec: float,
) -> tuple[float, str]:
    """Select genre-appropriate target LUFS when auto-LUFS (0.0) is enabled."""
    st = stats or {}
    ap = auto_plan or {}
    genre = str(ap.get("genre_hint") or st.get("genre_hint") or "music")
    plr_db = float(st.get("plr_db", 10.0) or 10.0)

    if st.get("is_noisy_speech") or st.get("is_speech_tag") or genre == "speech":
        return -16.0, "AutoLUFS(-16/speech)"
    if st.get("is_classical_tag") or genre == "classical_acoustic" or plr_db >= 13.5:
        return -18.0, "AutoLUFS(-18/dynamic)"
    if duration_sec > 900.0 or genre in {"electronic", "hiphop"}:
        return -12.0, "AutoLUFS(-12/club)"
    return -14.0, "AutoLUFS(-14/std)"


def resolve_smart_sample_rate(
    source_rate: int,
    clean: str,
    output_format: str,
    sr_wav_path: Path | None,
    auto_musical_stem: bool,
    demucs_musical: bool,
    is_studio_clean: bool = False,
) -> int | None:
    """Choose optimal output sample rate avoiding redundant non-integer resampling."""
    if output_format == "opus":
        return 48000 if (source_rate <= 0 or source_rate != 48000) else None
    if is_studio_clean and source_rate >= 44100:
        return None
    if clean == "ai_apollo":
        return 44100 if source_rate != 44100 else None
    if sr_wav_path is not None or auto_musical_stem or demucs_musical:
        return 48000
    if 0 < source_rate < 44100:
        return 48000
    return None
