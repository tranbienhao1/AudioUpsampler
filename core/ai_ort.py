"""Shared ONNX Runtime provider selection (CUDA -> DirectML -> CPU) and session creation."""

from __future__ import annotations

from pathlib import Path
import threading
from typing import Any
import weakref

import numpy as np

try:
    import onnxruntime as ort
except ImportError:  # pragma: no cover - optional runtime
    ort = None  # type: ignore[assignment]

_GPU_PROVIDERS = ("CUDAExecutionProvider", "DmlExecutionProvider")
MODELS_DIR = Path(__file__).resolve().parent.parent / "models"
_IOBINDING_DISABLED_SESSIONS: weakref.WeakSet[Any] = weakref.WeakSet()
_IOBINDING_DISABLED_IDS: set[int] = set()


def get_ort_providers() -> list[str]:
    """Return prioritized ONNX Runtime execution providers (CUDA -> DirectML -> CPU)."""
    if ort is None:
        return ["CPUExecutionProvider"]
    avail = ort.get_available_providers()
    for gpu_p in _GPU_PROVIDERS:
        if gpu_p in avail:
            return [gpu_p, "CPUExecutionProvider"]
    return ["CPUExecutionProvider"]


def has_gpu_provider(providers: list[str] | tuple[str, ...] | None) -> bool:
    """Return True if an active provider list includes CUDA or DirectML."""
    if not providers:
        return False
    return any(p in providers for p in _GPU_PROVIDERS)


def describe_accel(providers: list[str] | tuple[str, ...] | None) -> str:
    """Return human-readable accelerator label for status bar."""
    if providers:
        if "CUDAExecutionProvider" in providers:
            return "CUDA GPU + CPU"
        if "DmlExecutionProvider" in providers:
            return "DirectML GPU + CPU"
    return "CPU"


def create_ort_session(model_path: Path, opts: Any) -> Any:
    """Create optimized ONNX Runtime InferenceSession with CUDA/DML tuning and CPU fallback."""
    if ort is None:
        raise RuntimeError("Thiếu thư viện onnxruntime.")
    providers = get_ort_providers()
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    opts.enable_cpu_mem_arena = True
    if "DmlExecutionProvider" in providers:
        opts.enable_mem_pattern = False

    session_providers: list[Any] = list(providers)
    if "CUDAExecutionProvider" in providers:
        session_providers = [
            (
                "CUDAExecutionProvider",
                {
                    "device_id": 0,
                    "arena_extend_strategy": "kNextPowerOfTwo",
                    "cudnn_conv_algo_search": "HEURISTIC",
                },
            ),
            "CPUExecutionProvider",
        ]

    try:
        return ort.InferenceSession(str(model_path), sess_options=opts, providers=session_providers)
    except Exception:
        if providers != ["CPUExecutionProvider"]:
            opts.enable_mem_pattern = True
            return ort.InferenceSession(
                str(model_path),
                sess_options=opts,
                providers=["CPUExecutionProvider"],
            )
        raise


def _mark_iobinding_disabled(sess: Any) -> None:
    try:
        _IOBINDING_DISABLED_SESSIONS.add(sess)
    except TypeError:
        _IOBINDING_DISABLED_IDS.add(id(sess))


def _is_iobinding_disabled(sess: Any) -> bool:
    try:
        return sess in _IOBINDING_DISABLED_SESSIONS
    except TypeError:
        return id(sess) in _IOBINDING_DISABLED_IDS


def run_with_iobinding_safe(
    sess: Any,
    feed_dict: dict[str, Any],
    output_names: list[str],
    lock: threading.Lock | None = None,
) -> list[Any]:
    """Run ONNX InferenceSession using IOBinding with automatic permanent fallback to sess.run."""
    if _is_iobinding_disabled(sess) or not hasattr(sess, "io_binding"):
        if lock is not None:
            with lock:
                return sess.run(output_names, feed_dict)
        return sess.run(output_names, feed_dict)

    try:
        io = sess.io_binding()
        for name, arr in feed_dict.items():
            c_arr = np.ascontiguousarray(arr, dtype=np.float32) if getattr(arr, "dtype", None) == np.float32 else np.ascontiguousarray(arr)
            io.bind_cpu_input(name, c_arr)
        for out_name in output_names:
            io.bind_output(out_name, "cpu")
        if lock is not None:
            with lock:
                sess.run_with_iobinding(io)
        else:
            sess.run_with_iobinding(io)
        return [np.array(arr, copy=True) for arr in io.copy_outputs_to_cpu()]
    except Exception:
        _mark_iobinding_disabled(sess)
        if lock is not None:
            with lock:
                return sess.run(output_names, feed_dict)
        return sess.run(output_names, feed_dict)
