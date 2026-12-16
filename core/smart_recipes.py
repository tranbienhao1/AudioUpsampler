"""Curated end-to-end automation recipes and GUI-to-CLI command generator."""

from __future__ import annotations

import shlex
from typing import Any

_RECIPE_DEFAULTS: dict[str, Any] = {
    "format": "FLAC 16-bit (Nhẹ ~45%)",
    "rate": "Tự động (Tối ưu)",
    "clean": "Tự động (Thông minh)",
    "lufs_target": "Tự động (Theo thể loại)",
    "normalize": False,
    "overwrite": False,
    "keep_tree": True,
    "resume": True,
    "export_stems": False,
    "ai_shifts": False,
    "package_rar": False,
    "trim_silence": False,
    "sponsorblock": False,
    "split_chapters": False,
    "qa": True,
    "album_rg": False,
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
}

AUTOMATION_RECIPES: dict[str, dict[str, Any]] = {
    "overnight_hires_master": {
        "title": "Master Hi-Res Qua Đêm (Toàn Diện)",
        "desc": "AI Thông minh + FLAC 24-bit + Auto-QA + Rules + DeClip + StereoFix + MonoBass + Warmth nhẹ + Manifest SHA-256.",
        "settings": {
            "format": "FLAC 24-bit (Hi-Res)",
            "rate": "Tự động (Tối ưu)",
            "clean": "Tự động (Thông minh)",
            "normalize": False,
            "qa": True,
            "auto_rules": True,
            "auto_cover": True,
            "auto_lyrics": True,
            "smart_retry": True,
            "auto_quarantine": True,
            "auto_manifest": True,
            "auto_fade": True,
            "fix_tags": True,
            "auto_stereo_fix": True,
            "auto_mood_tag": True,
            "auto_declip": True,
            "auto_monobass": True,
            "analog_warmth": "subtle",
            "ultra_smooth": True,
        },
    },
    "dj_crate_prep": {
        "title": "Chuẩn Bị Crate DJ / Club",
        "desc": "-11 LUFS + đo BPM/Camelot + bảo vệ Bass Mono <120Hz + DeClip + StereoFix + Auto-Fade + Chapter & tên DJ.",
        "settings": {
            "format": "FLAC 16-bit (Nhẹ ~45%)",
            "rate": "48000 Hz",
            "clean": "Tự động (Thông minh)",
            "normalize": True,
            "lufs_target": "-11 LUFS (Club/DJ)",
            "auto_bpm_key": True,
            "auto_monobass": True,
            "auto_declip": True,
            "auto_stereo_fix": True,
            "auto_fade": True,
            "auto_chapters": True,
            "smart_retry": True,
            "name_template": "dj_bpm_key",
            "qa": True,
        },
    },
    "podcast_studio_clean": {
        "title": "Phòng Thu Podcast / Giọng Nói",
        "desc": "Restore Pro + nén khoảng lặng & cân giọng Podcast + lọc ù điện 50/60Hz + DeClip + -16 LUFS.",
        "settings": {
            "format": "FLAC 16-bit (Nhẹ ~45%)",
            "rate": "48000 Hz",
            "clean": "Phục chế toàn diện (DeepFilterNet3 48k + Bass Mono)",
            "normalize": True,
            "lufs_target": "-16 LUFS (Apple Music)",
            "podcast_polish": True,
            "auto_dehum": True,
            "auto_declip": True,
            "auto_fade": True,
            "fix_tags": True,
            "auto_chapters": True,
            "smart_retry": True,
            "ultra_smooth": True,
            "qa": True,
        },
    },
    "youtube_archiver": {
        "title": "Lưu Trữ YouTube Sạch Đẹp",
        "desc": "SponsorBlock + DeClip + Auto-Fade + lọc tên & sửa Tag + ảnh bìa iTunes + Lyric LRCLIB + đóng gói .RAR.",
        "settings": {
            "format": "FLAC 24-bit (Hi-Res)",
            "rate": "Tự động (Tối ưu)",
            "clean": "Tự động (Thông minh)",
            "normalize": True,
            "lufs_target": "-14 LUFS (YouTube/Spotify)",
            "sponsorblock": True,
            "smart_organize": True,
            "auto_cover": True,
            "auto_lyrics": True,
            "auto_fade": True,
            "fix_tags": True,
            "auto_declip": True,
            "smart_retry": True,
            "package_rar": True,
            "qa": True,
        },
    },
    "vinyl_restoration": {
        "title": "Phục Chế Đĩa Than / Băng Cối",
        "desc": "Chế độ Vinyl + DeClip + DeHum 50/60Hz + StereoFix + làm ấm nhẹ + Auto-Fade + FLAC 24-bit & Manifest.",
        "settings": {
            "format": "FLAC 24-bit (Hi-Res)",
            "rate": "96000 Hz",
            "clean": "Phục chế bản thu cũ",
            "normalize": False,
            "auto_declip": True,
            "auto_dehum": True,
            "auto_stereo_fix": True,
            "auto_fade": True,
            "auto_manifest": True,
            "smart_retry": True,
            "analog_warmth": "subtle",
            "ultra_smooth": True,
            "qa": True,
        },
    },
    "audiophile_archival": {
        "title": "Lưu Trữ Album Audiophile Chuẩn Bit-Perfect",
        "desc": "Giữ nguyên Sample Rate & độ động gốc (DR14), không can thiệp màu âm, ReplayGain 2.0, Auto-QA & SHA-256.",
        "settings": {
            "format": "FLAC 24-bit (Hi-Res)",
            "rate": "Giữ nguyên",
            "clean": "Tắt",
            "normalize": False,
            "keep_tree": True,
            "album_rg": True,
            "auto_cover": True,
            "smart_retry": True,
            "auto_manifest": True,
            "auto_quarantine": True,
            "qa": True,
        },
    },
}


def get_recipe_payload(recipe_key: str) -> tuple[dict[str, Any], str]:
    """Return clean baseline-merged (settings_dict, description) for a named automation recipe."""
    rec = AUTOMATION_RECIPES.get(recipe_key)
    if not rec:
        raise KeyError(f"Không tìm thấy recipe: {recipe_key}")
    merged = dict(_RECIPE_DEFAULTS)
    merged.update(rec["settings"])
    return merged, str(rec["desc"])


def build_cli_command_from_settings(
    settings: dict[str, Any],
    inputs: list[str] | None = None,
) -> str:
    """Translate a GUI settings payload into a reproducible CLI command string."""
    from pipeline import CLEAN_LABEL_TO_KEY, FORMAT_LABEL_TO_KEY, LUFS_PRESETS

    parts = ["py", "upsample.py"]
    for src in (inputs or []):
        if src:
            parts.append(shlex.quote(src))

    fmt_key = FORMAT_LABEL_TO_KEY.get(str(settings.get("format") or ""), "flac16")
    parts += ["--format", fmt_key]

    rate_lbl = str(settings.get("rate") or "48000 Hz")
    if rate_lbl == "Tự động (Tối ưu)":
        parts += ["--rate", "-1"]
    elif rate_lbl == "Giữ nguyên":
        parts += ["--rate", "0"]
    else:
        try:
            parts += ["--rate", str(int(rate_lbl.split()[0]))]
        except Exception:
            parts += ["--rate", "48000"]

    clean_key = CLEAN_LABEL_TO_KEY.get(str(settings.get("clean") or ""), "auto")
    parts += ["--clean", clean_key]

    if settings.get("normalize"):
        parts.append("--normalize")
        lufs_val = LUFS_PRESETS.get(str(settings.get("lufs_target") or ""), -14.0)
        parts += ["--target-lufs", str(lufs_val)]

    out_dir = str(settings.get("output_dir") or "").strip()
    if out_dir:
        parts += ["-o", shlex.quote(out_dir)]

    flag_map = (
        ("overwrite", "--overwrite"),
        ("resume", "--resume"),
        ("qa", "--qa"),
        ("smart_organize", "--smart-organize"),
        ("auto_cover", "--auto-cover"),
        ("auto_bpm_key", "--auto-bpm-key"),
        ("auto_rules", "--auto-rules"),
        ("auto_lyrics", "--auto-lyrics"),
        ("auto_quarantine", "--auto-quarantine"),
        ("auto_manifest", "--manifest"),
        ("auto_fade", "--auto-fade"),
        ("fix_tags", "--fix-tags"),
        ("auto_stereo_fix", "--auto-stereo-fix"),
        ("auto_mood_tag", "--auto-mood-tag"),
        ("podcast_polish", "--podcast-polish"),
        ("auto_dehum", "--auto-dehum"),
        ("auto_declip", "--auto-declip"),
        ("auto_monobass", "--auto-monobass"),
        ("sponsorblock", "--sponsorblock"),
        ("split_chapters", "--split-chapters"),
        ("trim_silence", "--trim-silence"),
        ("album_rg", "--album-replaygain"),
        ("export_previews", "--export-previews"),
        ("auto_chapters", "--auto-chapters"),
        ("ultra_smooth", "--ultra-smooth"),
    )
    for k, flag in flag_map:
        if settings.get(k):
            parts.append(flag)

    tpl = str(settings.get("name_template") or "").strip()
    if tpl:
        parts += ["--name-template", shlex.quote(tpl)]
    warmth = str(settings.get("analog_warmth") or "").strip()
    if warmth:
        parts += ["--analog-warmth", warmth]

    return " ".join(parts)
