"""Scheduled batch execution helpers: delay minutes, HH:MM wall-clock timer, countdown."""

from __future__ import annotations

from datetime import datetime, timedelta
import math
import os
from pathlib import Path
import re
import subprocess
import threading
import time
from typing import Callable

_HHMM_RE = re.compile(r"^\s*(\d{1,2}):(\d{2})\s*$")


def windows_task_launcher_path(task_name: str) -> Path:
    """Return a persistent per-user launcher path for long task commands."""

    name = re.sub(r"[^A-Za-z0-9_.-]+", "_", (task_name or "").strip()) or "AudioUpsampler-30min"
    local_app_data = Path(os.environ.get("LOCALAPPDATA", Path.home() / "AppData" / "Local"))
    return local_app_data / "AudioUpsampler" / "tasks" / f"{name}.cmd"


def write_windows_task_launcher(path: Path | str, command: str) -> Path:
    """Write a persistent batch launcher used when schtasks /TR is too long."""

    launcher = Path(path).expanduser()
    launcher.parent.mkdir(parents=True, exist_ok=True)
    launcher.write_text(f"@echo off\r\n{command}\r\n", encoding="utf-8", newline="")
    return launcher


def build_windows_task_command(
    *,
    python_exe: Path | str,
    script_path: Path | str,
    inputs: list[Path | str],
    output_dir: Path | str | None = None,
    clean: str = "auto",
    output_format: str = "flac24",
    sample_rate: int = 48000,
    normalize: bool = False,
    target_lufs: float = -14.0,
    run_qa: bool = True,
    schedule_minutes: int = 30,
) -> str:
    """Build a persistent scheduled command with non-overlapping chaining."""

    minutes = int(schedule_minutes)
    if minutes < 1:
        raise ValueError("Chu kỳ lịch phải lớn hơn 0 phút")
    command: list[str] = [str(python_exe), str(Path(script_path).expanduser().resolve())]
    command.extend(str(Path(item).expanduser().resolve()) for item in inputs)
    if output_dir is not None:
        command.extend(["--output-dir", str(Path(output_dir).expanduser().resolve())])
    command.extend(
        [
            "--clean",
            clean,
            "--format",
            output_format,
            "--resume",
            "--no-package-rar",
            "--schedule-minutes",
            str(minutes),
        ]
    )
    if sample_rate is not None:
        command.extend(["--rate", str(int(sample_rate))])
    if normalize:
        command.append("--normalize")
        command.extend(["--target-lufs", str(float(target_lufs))])
    if run_qa:
        command.append("--qa")
    return subprocess.list2cmdline(command)


def install_windows_task(
    *,
    task_name: str,
    command: str,
    interval_minutes: int = 30,
) -> str:
    """Create or replace a recurring Windows Task Scheduler task."""

    if os.name != "nt":
        raise RuntimeError("Windows Task Scheduler chỉ dùng được trên Windows")
    name = (task_name or "").strip()
    if not name:
        raise ValueError("Tên task không được để trống")
    minutes = int(interval_minutes)
    if minutes < 1 or minutes > 525600:
        raise ValueError("Chu kỳ task phải từ 1 đến 525600 phút")
    result = subprocess.run(
        [
            "schtasks",
            "/Create",
            "/TN",
            name,
            "/TR",
            command,
            "/SC",
            "MINUTE",
            "/MO",
            str(minutes),
            "/F",
        ],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    if result.returncode:
        raise RuntimeError(result.stderr.strip() or result.stdout.strip() or "Không tạo được Windows Task")
    return result.stdout.strip() or f"Đã đăng ký task {name}"


def uninstall_windows_task(task_name: str) -> str:
    """Delete a Windows Task Scheduler task."""

    if os.name != "nt":
        raise RuntimeError("Windows Task Scheduler chỉ dùng được trên Windows")
    name = (task_name or "").strip()
    if not name:
        raise ValueError("Tên task không được để trống")
    result = subprocess.run(
        ["schtasks", "/Delete", "/TN", name, "/F"],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    if result.returncode:
        raise RuntimeError(result.stderr.strip() or result.stdout.strip() or "Không xóa được Windows Task")
    return result.stdout.strip() or f"Đã xóa task {name}"


def query_windows_task(task_name: str) -> str:
    """Return the current Task Scheduler task details."""

    if os.name != "nt":
        raise RuntimeError("Windows Task Scheduler chỉ dùng được trên Windows")
    name = (task_name or "").strip()
    result = subprocess.run(
        ["schtasks", "/Query", "/TN", name, "/FO", "LIST", "/V"],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    if result.returncode:
        raise RuntimeError(result.stderr.strip() or result.stdout.strip() or "Không đọc được Windows Task")
    return result.stdout.strip()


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


def run_chained_schedule(
    run_once: Callable[[int], int],
    *,
    interval_minutes: float = 30.0,
    max_runs: int = 0,
    stop_event: threading.Event | None = None,
    status_cb: Callable[[str], None] | None = None,
    wake_cb: Callable[[], bool] | None = None,
    poll_seconds: float = 1.0,
) -> int:
    """Run non-overlapping batches on a recurring schedule.

    The first batch starts immediately. A batch that finishes before the next
    interval leaves the scheduler waiting for the next tick. If it runs past
    the tick, the next batch starts immediately after the current one, so work
    is chained without overlap or dropped schedules. ``wake_cb`` can start a
    batch early when new work appears. ``max_runs=0`` means run until
    interrupted or until ``stop_event`` is set.
    """

    interval_sec = float(interval_minutes) * 60.0
    if not math.isfinite(interval_sec) or interval_sec <= 0.0:
        raise ValueError("Khoảng lịch phải lớn hơn 0 phút")
    if max_runs < 0:
        raise ValueError("Số lượt lịch không được âm")
    if not math.isfinite(float(poll_seconds)) or float(poll_seconds) <= 0.0:
        raise ValueError("Khoảng thăm dò phải lớn hơn 0 giây")
    cancel = stop_event or threading.Event()
    next_due = time.monotonic()
    run_count = 0
    had_error = False
    while max_runs == 0 or run_count < max_runs:
        remaining = next_due - time.monotonic()
        if remaining > 0:
            if status_cb is not None:
                status_cb(f"Lượt kế tiếp sau {format_countdown(remaining)}")
            while remaining > 0:
                if wake_cb is not None:
                    try:
                        if wake_cb():
                            break
                    except OSError:
                        pass
                wait_for = min(float(poll_seconds), remaining)
                if cancel.wait(timeout=wait_for):
                    break
                remaining = next_due - time.monotonic()
        if cancel.is_set():
            break
        run_count += 1
        if status_cb is not None:
            status_cb(f"Bắt đầu lượt tự động #{run_count}")
        try:
            run_code = int(run_once(run_count) or 0)
            had_error = had_error or run_code != 0
        except KeyboardInterrupt:
            cancel.set()
            break
        next_due += interval_sec
        # A long-running batch makes the next due time overdue. Clamp it to
        # now so the queued batch starts immediately after the current one.
        if next_due < time.monotonic():
            next_due = time.monotonic()
    return 1 if had_error else 0
