"""Rule-based per-file configuration overrides (Podcast, DJ Mixset, Vinyl, Classical, Legacy MP3)."""

from __future__ import annotations

import json
from pathlib import Path
import re
from typing import Any

DEFAULT_RULES_PATH = Path(__file__).resolve().parent.parent / "upsample_rules.json"

DEFAULT_SMART_RULES: list[dict[str, Any]] = [
    {
        "name": "podcast_speech",
        "pattern": r"(?:podcast|voice|speech|interview|audiobook|talk|lecture)",
        "overrides": {
            "clean": "restore_pro",
            "normalize": True,
            "target_lufs": -16.0,
            "output_format": "flac16",
            "podcast_polish": True,
            "auto_dehum": True,
            "auto_fade": True,
        },
    },
    {
        "name": "dj_mixset",
        "pattern": r"(?:dj|mixset|club|edm|remix|nonstop|mashup)",
        "min_duration_sec": 900.0,
        "overrides": {
            "clean": "auto",
            "normalize": True,
            "target_lufs": -11.0,
            "auto_bpm_key": True,
            "auto_monobass": True,
            "auto_fade": True,
        },
    },
    {
        "name": "vinyl_tape",
        "pattern": r"(?:vinyl|cassette|tape|lp\s*rip|turntable)",
        "overrides": {
            "clean": "vinyl",
            "output_format": "flac24",
            "auto_dehum": True,
            "auto_declip": True,
            "auto_fade": True,
            "analog_warmth": "subtle",
        },
    },
    {
        "name": "classical_acoustic",
        "pattern": r"(?:classical|piano|acoustic|jazz|orchestra|symphony|violin|cello)",
        "overrides": {
            "clean": "auto",
            "normalize": False,
            "output_format": "flac24",
        },
    },
    {
        "name": "legacy_lossy",
        "extensions": [".mp3", ".wma"],
        "overrides": {
            "clean": "ai_apollo",
            "output_format": "flac24",
            "auto_declip": True,
            "auto_fade": True,
            "fix_tags": True,
        },
    },
]


def load_rules(path: Path | None = None) -> list[dict[str, Any]]:
    """Load custom JSON routing rules if present, otherwise return DEFAULT_SMART_RULES."""
    target = Path(path).expanduser().resolve() if path is not None else DEFAULT_RULES_PATH
    if target.is_file():
        try:
            raw = json.loads(target.read_text(encoding="utf-8"))
            if isinstance(raw, list) and all(isinstance(r, dict) for r in raw):
                return [dict(r) for r in raw]
        except Exception:
            pass
    return [dict(r) for r in DEFAULT_SMART_RULES]


def resolve_file_overrides(
    source: Path,
    *,
    duration_sec: float = 0.0,
    rules: list[dict[str, Any]] | None = None,
) -> tuple[dict[str, Any], str]:
    """Return (overrides_dict, rule_name) for the first matching rule, or ({}, '')."""
    active_rules = rules if rules is not None else load_rules()
    path_str = str(source)
    ext = source.suffix.lower()
    dur = float(duration_sec or 0.0)

    for rule in active_rules:
        name = str(rule.get("name") or "custom").strip()
        overrides = rule.get("overrides")
        if not isinstance(overrides, dict) or not overrides:
            continue

        matched = False
        pat = str(rule.get("pattern") or "").strip()
        if pat:
            try:
                if re.search(pat, path_str, re.I):
                    matched = True
            except re.error:
                pass

        exts = rule.get("extensions")
        if not matched and isinstance(exts, (list, tuple)):
            norm_exts = {str(e).lower() for e in exts}
            if ext in norm_exts:
                matched = True

        min_dur = rule.get("min_duration_sec")
        if not matched and min_dur is not None:
            try:
                if dur > 0.0 and dur >= float(min_dur):
                    matched = True
            except (TypeError, ValueError):
                pass

        if matched:
            return dict(overrides), name

    return {}, ""
