"""Declarative IFTTT event trigger evaluator for track_done and batch_done events."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

DEFAULT_TRIGGERS_PATH = Path(__file__).resolve().parent.parent / "upsample_triggers.json"

DEFAULT_TRIGGERS: list[dict[str, Any]] = [
    {
        "name": "qa_fail_quarantine",
        "enabled": True,
        "event": "track_done",
        "condition": {"field": "qa_status", "op": "==", "value": "FAIL"},
        "action": "quarantine",
    },
    {
        "name": "long_track_chapters",
        "enabled": True,
        "event": "track_done",
        "condition": {"field": "duration_sec", "op": ">=", "value": 900},
        "action": "auto_chapters",
    },
    {
        "name": "low_grade_review",
        "enabled": True,
        "event": "track_done",
        "condition": {"field": "grade", "op": "in", "value": ["D", "F"]},
        "action": "flag_review",
    },
    {
        "name": "batch_err_webhook",
        "enabled": True,
        "event": "batch_done",
        "condition": {"field": "err_count", "op": ">", "value": 0},
        "action": "webhook",
    },
]


def load_triggers(path: Path | None = None) -> list[dict[str, Any]]:
    """Load custom triggers JSON if present, otherwise return DEFAULT_TRIGGERS."""
    target = Path(path).expanduser().resolve() if path is not None else DEFAULT_TRIGGERS_PATH
    if target.is_file():
        try:
            raw = json.loads(target.read_text(encoding="utf-8"))
            if isinstance(raw, list):
                return [dict(t) for t in raw if isinstance(t, dict)]
        except Exception:
            pass
    return [dict(t) for t in DEFAULT_TRIGGERS]


def save_triggers(triggers: list[dict[str, Any]], path: Path | None = None) -> Path:
    """Save triggers list atomically to JSON."""
    target = Path(path).expanduser().resolve() if path is not None else DEFAULT_TRIGGERS_PATH
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(f"{target.name}.tmp")
    tmp.write_text(json.dumps(triggers, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(target)
    return target


def _match_condition(cond: Any, ctx: dict[str, Any]) -> bool:
    if not isinstance(cond, dict):
        return False
    field = str(cond.get("field") or "").strip()
    op = str(cond.get("op") or "==").strip()
    target_val = cond.get("value")
    if not field or field not in ctx:
        return False
    actual = ctx[field]
    try:
        if op == "==":
            return actual == target_val
        if op == "!=":
            return actual != target_val
        if op == ">":
            return float(actual) > float(target_val)
        if op == ">=":
            return float(actual) >= float(target_val)
        if op == "<":
            return float(actual) < float(target_val)
        if op == "<=":
            return float(actual) <= float(target_val)
        if op == "in":
            return isinstance(target_val, (list, tuple, set)) and (actual in target_val)
        if op == "contains":
            return str(target_val) in str(actual)
    except (TypeError, ValueError):
        return False
    return False


def evaluate_triggers(
    event_type: str,
    context: dict[str, Any],
    triggers: list[dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    """Return list of enabled triggers matching event_type and context."""
    active = triggers if triggers is not None else load_triggers()
    matched: list[dict[str, Any]] = []
    ev = (event_type or "").strip()
    for trig in active:
        if not trig.get("enabled", True):
            continue
        if str(trig.get("event") or "").strip() != ev:
            continue
        if _match_condition(trig.get("condition"), context):
            matched.append(dict(trig))
    return matched
