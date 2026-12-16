"""Scheduled batch execution helpers: delay minutes, HH:MM wall-clock timer, countdown."""

from __future__ import annotations

from datetime import datetime, timedelta
import re
import threading
import time
from typing import Callable

_HHMM_RE = re.compile(r"^\s*(\d{1,2}):(\d{2})\s*$")


def compute_delay_seconds(
    *,
    delay_minutes: float = 0.0,
    run_at_hhmm: str = "",
    now_ts: float | None = None,
) -> float:
    """Compute seconds to wait from now_ts (or current time) before starting a batch."""
    hhmm = (run_at_hhmm or "").strip()
    if hhmm:
        m = _HHMM_RE.match(hhmm)
        if not m:
            raise ValueError(f"Định dạng giờ không hợp lệ (cần HH:MM): {hhmm!r}")
        hour = int(m.group(1))
        minute = int(m.group(2))
        if not (0 <= hour <= 23 and 0 <= minute <= 59):
            raise ValueError(f"Giờ/phút ngoài phạm vi 00:00..23:59: {hhmm!r}")
        now_dt = datetime.fromtimestamp(now_ts) if now_ts is not None else datetime.now()
        target_dt = now_dt.replace(hour=hour, minute=minute, second=0, microsecond=0)
        if target_dt <= now_dt:
            target_dt = target_dt + timedelta(days=1)
        return max(0.0, (target_dt - now_dt).total_seconds())

    return max(0.0, float(delay_minutes) * 60.0)


def format_countdown(seconds: float) -> str:
    """Format remaining seconds as MM:SS or HH:MM:SS."""
    sec = max(0, int(round(float(seconds))))
    if sec <= 0:
        return "00:00"
    hrs, rem = divmod(sec, 3600)
    mins, secs = divmod(rem, 60)
    if hrs > 0:
        return f"{hrs:02d}:{mins:02d}:{secs:02d}"
    return f"{mins:02d}:{secs:02d}"


def wait_until_ready(
    delay_sec: float,
    *,
    cancel_event: threading.Event | None = None,
    tick_cb: Callable[[float], None] | None = None,
    poll_sec: float = 0.5,
) -> bool:
    """Wait for delay_sec with periodic ticks; return False if cancelled early."""
    total = max(0.0, float(delay_sec))
    if total <= 0.0:
        return not (cancel_event is not None and cancel_event.is_set())

    deadline = time.monotonic() + total
    step = max(0.05, float(poll_sec))
    while True:
        if cancel_event is not None and cancel_event.is_set():
            return False
        rem = deadline - time.monotonic()
        if rem <= 0.0:
            if tick_cb is not None:
                tick_cb(0.0)
            return True
        if tick_cb is not None:
            tick_cb(rem)
        wait_for = min(step, rem)
        if cancel_event is not None:
            if cancel_event.wait(timeout=wait_for):
                return False
        else:
            time.sleep(wait_for)
