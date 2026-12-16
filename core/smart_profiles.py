"""Profile validator, A/B diff comparator, and folder-based profile synthesizer."""

from __future__ import annotations

from pathlib import Path
from typing import Any

_AUDIO_EXTS = frozenset({
    ".mp3", ".wav", ".flac", ".m4a", ".aac", ".ogg", ".opus", ".webm", ".wma", ".alac", ".aiff", ".aif",
})
_LOSSY_EXTS = frozenset({".mp3", ".m4a", ".aac", ".ogg", ".opus", ".webm", ".wma"})

_STR_KEYS = (
    "output_dir", "rate", "format", "clean", "reference", "lufs_target",
    "yt_cookies", "theme", "active_preset", "companion_format", "post_action",
    "name_template", "webhook_url", "post_cmd",
)
_BOOL_KEYS = (
    "normalize", "overwrite", "keep_tree", "resume", "export_stems", "ai_shifts",
    "package_rar", "trim_silence", "sponsorblock", "split_chapters", "qa",
    "album_rg", "clip_watch", "smart_organize", "smart_sort", "auto_cover",
    "auto_bpm_key", "archive_originals", "auto_rules", "auto_lyrics",
    "smart_retry", "auto_quarantine", "auto_manifest", "auto_fade", "fix_tags",
    "export_previews", "auto_chapters", "auto_stereo_fix", "auto_mood_tag",
    "podcast_polish", "auto_dehum", "auto_declip",
)


def diff_profiles(profile_a: dict[str, Any], profile_b: dict[str, Any]) -> list[dict[str, Any]]:
    """Return sorted list of keys that differ between profile_a and profile_b."""
    all_keys = sorted(set(profile_a.keys()) | set(profile_b.keys()))
    diffs: list[dict[str, Any]] = []
    for k in all_keys:
        va = profile_a.get(k)
        vb = profile_b.get(k)
        if va != vb:
            diffs.append({"key": k, "a": va, "b": vb})
    return diffs


def validate_profile(data: dict[str, Any]) -> tuple[bool, list[str]]:
    """Validate known profile schema types and return (is_valid, error_messages)."""
    if not isinstance(data, dict):
        return False, ["Profile phải là JSON object."]
    errs: list[str] = []
    for k in _STR_KEYS:
        if k in data and not isinstance(data[k], str):
            errs.append(f"Trường '{k}' phải là chuỗi.")
    for k in _BOOL_KEYS:
        if k in data and not isinstance(data[k], bool):
            errs.append(f"Trường '{k}' phải là boolean (true/false).")
    if "theme" in data and isinstance(data["theme"], str) and data["theme"].lower() not in ("light", "dark", ""):
        errs.append("Trường 'theme' chỉ nhận 'light' hoặc 'dark'.")
    try:
        from pipeline import CLEAN_LABEL_TO_KEY, FORMAT_LABEL_TO_KEY, LUFS_PRESETS

        fmt_v = data.get("format")
        if isinstance(fmt_v, str) and fmt_v and fmt_v not in FORMAT_LABEL_TO_KEY:
            errs.append(f"Định dạng không hợp lệ: {fmt_v}")
        clean_v = data.get("clean")
        if isinstance(clean_v, str) and clean_v and clean_v not in CLEAN_LABEL_TO_KEY:
            errs.append(f"Chế độ AI không hợp lệ: {clean_v}")
        lufs_v = data.get("lufs_target")
        if isinstance(lufs_v, str) and lufs_v and lufs_v not in LUFS_PRESETS:
            errs.append(f"Mức LUFS không hợp lệ: {lufs_v}")
    except Exception:
        pass
    return (len(errs) == 0), errs


def synthesize_profile_from_folder(
    folder: Path,
    *,
    sample_limit: int = 8,
) -> tuple[dict[str, Any], str]:
    """Inspect up to sample_limit audio files in folder and synthesize an optimal GUI profile."""
    root = Path(folder).expanduser().resolve()
    if not root.is_dir():
        raise FileNotFoundError(root)

    files = sorted(
        (p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in _AUDIO_EXTS),
        key=lambda x: str(x).lower(),
    )[: max(1, int(sample_limit))]
    if not files:
        raise ValueError(f"Không tìm thấy tệp âm thanh nào trong {root}")

    lossy_cnt = sum(1 for p in files if p.suffix.lower() in _LOSSY_EXTS)
    durations: list[float] = []
    rates: list[int] = []
    for p in files:
        try:
            from audio_metrics import inspect_audio

            info = inspect_audio(p)
            durations.append(float(info.get("duration") or 0.0))
            rates.append(int(info.get("sample_rate") or 44100))
        except Exception:
            pass

    avg_dur = sum(durations) / float(len(durations)) if durations else 240.0
    max_sr = max(rates) if rates else 44100
    mostly_lossy = lossy_cnt >= (len(files) / 2.0)

    if avg_dur >= 900.0:
        profile = {
            "format": "FLAC 16-bit (Nhẹ ~45%)",
            "rate": "48000 Hz",
            "clean": "Tự động (Thông minh)",
            "normalize": True,
            "lufs_target": "-11 LUFS (Club/DJ)",
            "auto_bpm_key": True,
            "auto_monobass": True,
            "auto_fade": True,
            "auto_chapters": True,
            "smart_retry": True,
            "qa": True,
        }
        reason = f"Phát hiện file dài (TB {avg_dur / 60:.0f} phút) -> tối ưu DJ/Mixset + MonoBass + Auto Chapter + -11 LUFS."
    elif mostly_lossy:
        profile = {
            "format": "FLAC 24-bit (Hi-Res)",
            "rate": "Tự động (Tối ưu)",
            "clean": "Tự động (Thông minh)",
            "normalize": False,
            "auto_fade": True,
            "fix_tags": True,
            "auto_declip": True,
            "auto_stereo_fix": True,
            "smart_retry": True,
            "qa": True,
        }
        reason = f"Phát hiện nguồn lossy ({lossy_cnt}/{len(files)} tệp) -> phục chế AI dải cao + FLAC 24-bit + Auto-DeClip + StereoFix."
    else:
        profile = {
            "format": "FLAC 24-bit (Hi-Res)" if max_sr >= 88200 else "FLAC 16-bit (Nhẹ ~45%)",
            "rate": "Giữ nguyên",
            "clean": "Tắt",
            "normalize": False,
            "album_rg": True,
            "auto_manifest": True,
            "auto_quarantine": True,
            "qa": True,
        }
        reason = f"Phát hiện nguồn Lossless ({max_sr} Hz) -> giữ nguyên bit-perfect + ReplayGain Album + SHA-256."

    return profile, reason
