"""Pause/resume batch gate and RAM-pressure AI session throttling helpers."""

from __future__ import annotations

import gc
import threading
from typing import Any, Callable

_HEAVY_AI_MODES = frozenset({
    "master_ai",
    "stem_hq",
    "stem_roformer",
    "stem_pro",
    "stem_demucs",
    "musical_4stem",
    "restore_pro",
    "dereverb",
    "ai_apollo",
    "ai_apbwe",
    "ai_novasr",
    "ai_sr",
    "auto",
})


class BatchGate:
    """Thread-safe Pause/Resume gate that unblocks immediately on cancellation."""

    def __init__(self) -> None:
        self._run_ev = threading.Event()
        self._run_ev.set()

    def pause(self) -> None:
        self._run_ev.clear()

    def resume(self) -> None:
        self._run_ev.set()

    def is_paused(self) -> bool:
        return not self._run_ev.is_set()

    def wait_if_paused(
        self,
        cancel_event: threading.Event | None = None,
        poll_sec: float = 0.1,
    ) -> bool:
        """Block while paused; return False if cancel_event is set, True when clear to run."""
        step = max(0.02, float(poll_sec))
        while not self._run_ev.is_set():
            if cancel_event is not None and cancel_event.is_set():
                return False
            self._run_ev.wait(timeout=step)
        if cancel_event is not None and cancel_event.is_set():
            return False
        return True


def reclaim_ai_memory() -> int:
    """Release cached ONNX/AI sessions across core modules and run gc.collect()."""
    invoked = 0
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
                invoked += 1
        except Exception:
            pass
    gc.collect()
    return invoked


def check_memory_pressure(
    min_free_ram_gb: float = 1.5,
    *,
    avail_gb_override: float | None = None,
    release_fn: Callable[[], Any] | None = None,
) -> dict[str, Any]:
    """Check available RAM and reclaim AI caches if below min_free_ram_gb."""
    if avail_gb_override is not None:
        avail_gb: float | None = float(avail_gb_override)
    else:
        import smart_system

        avail_gb = smart_system.get_available_ram_gb()

    if avail_gb is None:
        return {"ok": True, "avail_gb": None, "reclaimed": False, "action": "ok"}

    threshold = float(min_free_ram_gb)
    if avail_gb < threshold:
        if release_fn is not None:
            release_fn()
        else:
            reclaim_ai_memory()
        if avail_gb_override is None:
            import smart_system

            refreshed = smart_system.get_available_ram_gb()
            if refreshed is not None:
                avail_gb = refreshed
        return {
            "ok": avail_gb >= threshold,
            "avail_gb": round(avail_gb, 2),
            "reclaimed": True,
            "action": "reclaimed_ai_cache",
        }

    return {
        "ok": True,
        "avail_gb": round(avail_gb, 2),
        "reclaimed": False,
        "action": "ok",
    }


def recommend_safe_workers(
    clean: str,
    avail_ram_gb: float | None = None,
    base_workers: int = 2,
) -> int:
    """Cap concurrent batch workers safely when available RAM is constrained."""
    cap = max(1, int(base_workers))
    if avail_ram_gb is not None:
        ram = float(avail_ram_gb)
        if ram < 2.5:
            cap = min(cap, 1)
        elif (clean or "").strip().lower() in _HEAVY_AI_MODES and ram < 4.5:
            cap = min(cap, 1)
    return max(1, min(int(base_workers), cap))
