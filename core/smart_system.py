"""Windows-safe system automation helpers: wake-lock, RAM/disk guards, and completion notify."""

from __future__ import annotations

import ctypes
import os
from pathlib import Path
import shutil

_ES_CONTINUOUS = 0x80000000
_ES_SYSTEM_REQUIRED = 0x00000001
_FLASHW_ALL = 0x00000003
_FLASHW_TIMERNOFG = 0x0000000C


class _MEMORYSTATUSEX(ctypes.Structure):
    _fields_ = [
        ("dwLength", ctypes.c_uint32),
        ("dwMemoryLoad", ctypes.c_uint32),
        ("ullTotalPhys", ctypes.c_uint64),
        ("ullAvailPhys", ctypes.c_uint64),
        ("ullTotalPageFile", ctypes.c_uint64),
        ("ullAvailPageFile", ctypes.c_uint64),
        ("ullTotalVirtual", ctypes.c_uint64),
        ("ullAvailVirtual", ctypes.c_uint64),
        ("ullAvailExtendedVirtual", ctypes.c_uint64),
    ]


class _FLASHWINFO(ctypes.Structure):
    _fields_ = [
        ("cbSize", ctypes.c_uint32),
        ("hwnd", ctypes.c_void_p),
        ("dwFlags", ctypes.c_uint32),
        ("uCount", ctypes.c_uint32),
        ("dwTimeout", ctypes.c_uint32),
    ]


def prevent_sleep(active: bool) -> bool:
    """Keep system awake during batch processing on Windows; return True if applied."""
    if os.name != "nt":
        return False
    try:
        flags = (_ES_CONTINUOUS | _ES_SYSTEM_REQUIRED) if active else _ES_CONTINUOUS
        res = ctypes.windll.kernel32.SetThreadExecutionState(ctypes.c_uint32(flags))
        return bool(res)
    except Exception:
        return False


def get_available_ram_gb() -> float | None:
    """Return available physical RAM in GiB on Windows, or None on non-Windows/error."""
    if os.name != "nt":
        return None
    try:
        stat = _MEMORYSTATUSEX()
        stat.dwLength = ctypes.sizeof(_MEMORYSTATUSEX)
        if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)):
            return None
        return float(stat.ullAvailPhys) / float(1024 ** 3)
    except Exception:
        return None


def check_disk_space_mb(target_dir: Path, required_mb: float = 100.0) -> tuple[bool, float]:
    """Return (has_enough_space, free_mb) for the nearest existing parent of target_dir."""
    probe = Path(target_dir).expanduser().resolve()
    while not probe.exists() and probe.parent != probe:
        probe = probe.parent
    usage = shutil.disk_usage(probe)
    free_mb = float(usage.free) / (1024.0 * 1024.0)
    return (free_mb >= float(required_mb)), round(free_mb, 1)


def notify_batch_complete(hwnd: int | None = None, beep: bool = True) -> None:
    """Play a gentle system sound and flash the taskbar icon on Windows when a batch completes."""
    if os.name != "nt":
        return
    if beep:
        try:
            import winsound

            winsound.MessageBeep(winsound.MB_ICONASTERISK)
        except Exception:
            pass
    if hwnd:
        try:
            info = _FLASHWINFO(
                cbSize=ctypes.sizeof(_FLASHWINFO),
                hwnd=ctypes.c_void_p(int(hwnd)),
                dwFlags=_FLASHW_ALL | _FLASHW_TIMERNOFG,
                uCount=3,
                dwTimeout=0,
            )
            ctypes.windll.user32.FlashWindowEx(ctypes.byref(info))
        except Exception:
            pass


def suspend_system() -> bool:
    """Put Windows system into Sleep state (non-hibernating) after batch completion."""
    if os.name != "nt":
        return False
    try:
        return bool(ctypes.windll.powrprof.SetSuspendState(False, False, False))
    except Exception:
        return False


def sort_entries_shortest_first(
    indexed_entries: list[tuple[int, tuple[Path, Path | None]]],
) -> list[tuple[int, tuple[Path, Path | None]]]:
    """Return a copy of indexed_entries sorted ascending by file size (Shortest Job First)."""
    def _key(item: tuple[int, tuple[Path, Path | None]]) -> tuple[int, int]:
        row_idx, (p, _root) = item
        try:
            sz = int(p.stat().st_size)
        except OSError:
            sz = 0
        return (sz, row_idx)

    return sorted(indexed_entries, key=_key)


def cleanup_orphan_part_files(directory: Path) -> int:
    """Remove stale .part.* or ._heal_* temporary files left by crashed runs in directory."""
    target = Path(directory)
    if not target.is_dir():
        return 0
    removed = 0
    try:
        for p in target.iterdir():
            if not p.is_file():
                continue
            if ".part." in p.name or p.name.startswith("._heal_"):
                try:
                    p.unlink(missing_ok=True)
                    removed += 1
                except OSError:
                    pass
    except OSError:
        pass
    return removed
