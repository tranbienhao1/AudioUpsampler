"""Harmonic Camelot-wheel & BPM track ordering for DJ sets and smooth mixes."""

from __future__ import annotations

from pathlib import Path
import re
from typing import Any, Callable

_CAMELOT_RE = re.compile(r"^\s*0?([1-9]|1[0-2])\s*([ABab])\s*$")
_CAMELOT_INLINE_RE = re.compile(r"\b0?(1[0-2]|[1-9])([ABab])\b")


def parse_camelot(code: str) -> tuple[int, str] | None:
    """Parse a Camelot notation string like '8A' or '12B' into (number, mode)."""
    m = _CAMELOT_RE.match(code or "")
    if not m:
        return None
    return int(m.group(1)), m.group(2).upper()


def extract_camelot_from_text(text: str) -> str:
    """Extract normalized Camelot code (e.g. '8A') from filename or tag text if present."""
    m = _CAMELOT_INLINE_RE.search(text or "")
    if not m:
        return ""
    return f"{int(m.group(1))}{m.group(2).upper()}"


def camelot_distance(k1: str, k2: str) -> int:
    """Compute harmonic distance on the Camelot wheel (0=exact, 1=adjacent/relative)."""
    p1 = parse_camelot(k1)
    p2 = parse_camelot(k2)
    if p1 is None or p2 is None:
        return 99
    n1, m1 = p1
    n2, m2 = p2
    if n1 == n2 and m1 == m2:
        return 0
    if n1 == n2:
        return 1
    step = min((n1 - n2) % 12, (n2 - n1) % 12)
    if m1 == m2 and step == 1:
        return 1
    return step + (0 if m1 == m2 else 1)


def sort_tracks_harmonically(tracks: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Order track dicts greedily along the Camelot wheel with BPM smoothness tie-breaking."""
    keyed: list[dict[str, Any]] = []
    unkeyed: list[dict[str, Any]] = []
    for tr in tracks:
        key_norm = extract_camelot_from_text(str(tr.get("key") or ""))
        item = dict(tr)
        item["key"] = key_norm
        try:
            item["bpm"] = float(tr.get("bpm") or 0.0)
        except (TypeError, ValueError):
            item["bpm"] = 0.0
        if parse_camelot(key_norm) is not None:
            keyed.append(item)
        else:
            unkeyed.append(item)

    if len(keyed) > 1:
        def _anchor_key(it: dict[str, Any]) -> tuple[float, int, str, str]:
            bpm = float(it.get("bpm") or 0.0)
            parsed = parse_camelot(str(it.get("key") or "")) or (99, "Z")
            p_name = str(it.get("path") or "")
            return (bpm if bpm > 0.0 else 9999.0, parsed[0], parsed[1], p_name.lower())

        remaining = list(keyed)
        anchor = min(remaining, key=_anchor_key)
        remaining.remove(anchor)
        ordered = [anchor]

        while remaining:
            cur = ordered[-1]
            cur_k = str(cur.get("key") or "")
            cur_bpm = float(cur.get("bpm") or 0.0)

            def _cand_score(pair: tuple[int, dict[str, Any]]) -> tuple[int, float, int]:
                idx, cand = pair
                dist = camelot_distance(cur_k, str(cand.get("key") or ""))
                c_bpm = float(cand.get("bpm") or 0.0)
                bpm_diff = abs(cur_bpm - c_bpm) if (cur_bpm > 0.0 and c_bpm > 0.0) else 50.0
                return (dist, bpm_diff, idx)

            best_idx, _best = min(enumerate(remaining), key=_cand_score)
            ordered.append(remaining.pop(best_idx))
        keyed = ordered

    unkeyed.sort(
        key=lambda it: (
            float(it.get("bpm") or 0.0) if float(it.get("bpm") or 0.0) > 0.0 else 9999.0,
            str(it.get("path") or "").lower(),
        )
    )
    return keyed + unkeyed


def reorder_paths_harmonically(
    paths: list[Path],
    probe_fn: Callable[[Path], tuple[float, str]] | None = None,
) -> tuple[list[Path], str]:
    """Reorder audio file Paths harmonically and return (ordered_paths, Vietnamese summary)."""
    if len(paths) <= 1:
        return list(paths), f"Hòa âm DJ: {len(paths)} bài (không cần sắp xếp)."

    tracks: list[dict[str, Any]] = []
    for p in paths:
        bpm = 0.0
        key = ""
        if probe_fn is not None:
            try:
                bpm, key = probe_fn(p)
            except Exception:
                bpm, key = 0.0, ""
        else:
            key = extract_camelot_from_text(p.stem)
            if not key:
                try:
                    import smart_dj

                    res = smart_dj.analyze_bpm_and_key(p)
                    bpm = float(res.get("bpm") or 0.0)
                    key = str(res.get("camelot") or "")
                except Exception:
                    bpm, key = 0.0, ""
        tracks.append({"path": p, "bpm": bpm, "key": key})

    sorted_tracks = sort_tracks_harmonically(tracks)
    ordered = [Path(t["path"]) for t in sorted_tracks]
    keyed_cnt = sum(1 for t in sorted_tracks if parse_camelot(str(t.get("key") or "")) is not None)
    smooth = 0
    for a, b in zip(sorted_tracks, sorted_tracks[1:]):
        if camelot_distance(str(a.get("key") or ""), str(b.get("key") or "")) <= 1:
            smooth += 1

    summary = f"Hòa âm DJ: đã xếp {len(ordered)} bài ({keyed_cnt} có Camelot, {smooth} chuyển tiếp mượt)."
    return ordered, summary
