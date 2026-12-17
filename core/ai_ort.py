"""Shared ONNX Runtime provider selection (CUDA -> DirectML -> CPU) and session creation."""

from __future__ import annotations

import os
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
_FP16_LOCK = threading.Lock()
_FP16_OP_BLOCK_LIST = [
    "LayerNormalization", "InstanceNormalization", "Softmax",
    "Pow", "ReduceMean", "ReduceSum", "Sin", "Cos", "Exp", "Log",
    "Sqrt", "Reciprocal", "Div", "STFT", "ISTFT", "Resize",
    "GridSample", "LSTM", "GRU", "RNN",
]


def _maybe_get_fp16_model(model_path: Path) -> Path | None:
    """Convert FP32 ONNX model to FP16 Tensor Core format once and cache it cleanly."""
    if os.environ.get("AUDIO_CUDA_FP16", "").strip().lower() not in ("1", "true", "yes"):
        return None
    low_name = model_path.name.lower()
    if "fp16" in low_name or "gtcrn" in model_path.stem.lower():
        return None
    if "df3" in [p.lower() for p in model_path.parts]:
        return None
    if model_path.with_name(model_path.name + ".data").is_file():
        return None
    try:
        src_size = model_path.stat().st_size
    except OSError:
        return None

    cache_dir = Path(os.environ.get("AUDIO_CUDA_FP16_CACHE") or (model_path.parent / "_fp16_cache"))
    fp16_path = cache_dir / f"{model_path.stem}_{src_size}.fp16.onnx"
    with _FP16_LOCK:
        if fp16_path.is_file() and fp16_path.stat().st_size > 0:
            return fp16_path
        try:
            import onnx  # type: ignore[import-not-found]
            from onnxconverter_common import float16  # type: ignore[import-not-found]
        except ImportError:
            return None

        cache_dir.mkdir(parents=True, exist_ok=True)
        tmp_path = cache_dir / f".{model_path.stem}_{os.getpid()}.tmp.onnx"
        try:
            model_proto = onnx.load(str(model_path))
            try:
                fp16_proto = float16.convert_float_to_float16(
                    model_proto, keep_io_types=True, op_block_list=_FP16_OP_BLOCK_LIST
                )
            except Exception:
                fp16_proto = float16.convert_float_to_float16(
                    model_proto,
                    keep_io_types=True,
                    op_block_list=_FP16_OP_BLOCK_LIST,
                    disable_shape_infer=True,
                )
            onnx.save(fp16_proto, str(tmp_path))
            if tmp_path.is_file() and tmp_path.stat().st_size > 0:
                os.replace(tmp_path, fp16_path)
                return fp16_path
        except Exception:
            pass
        finally:
            tmp_path.unlink(missing_ok=True)
        return None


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


def is_cuda_session(sess: Any) -> bool:
    """Return True if an ONNX Runtime session is actively using CUDA or TensorRT."""
    try:
        provs = sess.get_providers() or []
        return "CUDAExecutionProvider" in provs or "TensorrtExecutionProvider" in provs
    except Exception:
        return False


def describe_accel(providers: list[str] | tuple[str, ...] | None) -> str:
    """Return human-readable accelerator label for status bar."""
    if providers:
        if "CUDAExecutionProvider" in providers:
            return "CUDA GPU + CPU"
        if "DmlExecutionProvider" in providers:
            return "DirectML GPU + CPU"
    return "CPU"


def _is_trt_eligible(model_path: Path) -> bool:
    """Return True for fixed-shape MDX Conv2D models when AUDIO_CUDA_TRT=1."""
    if os.environ.get("AUDIO_CUDA_TRT", "").strip().lower() not in ("1", "true", "yes"):
        return False
    return model_path.stem in {"Kim_Vocal_2", "UVR-MDX-NET-Voc_FT", "Reverb_HQ_By_FoxJoy"}


def _build_trt_provider(model_path: Path) -> tuple[str, dict[str, Any]] | None:
    """Build TensorRT FP16 ExecutionProvider config with persistent engine cache."""
    if not _is_trt_eligible(model_path):
        return None
    cache_root = Path(os.environ.get("AUDIO_CUDA_TRT_CACHE") or (model_path.parent / "_trt_cache"))
    cache_dir = cache_root / model_path.stem
    require_cache = os.environ.get("AUDIO_CUDA_TRT_REQUIRE_CACHE", "").strip().lower() in ("1", "true", "yes")
    if require_cache and not (cache_dir.is_dir() and any(cache_dir.glob("*.engine"))):
        return None
    try:
        cache_dir.mkdir(parents=True, exist_ok=True)
    except OSError:
        return None
    is_512 = model_path.stem == "Reverb_HQ_By_FoxJoy"
    dim_t = 512 if is_512 else 256
    max_b = max(1, int(os.environ.get("AUDIO_CUDA_MDX_BATCH_512", "4") if is_512 else os.environ.get("AUDIO_CUDA_MDX_BATCH", "8")))
    opt_b = max(1, max_b // 2)
    return (
        "TensorrtExecutionProvider",
        {
            "device_id": 0,
            "trt_fp16_enable": True,
            "trt_engine_cache_enable": True,
            "trt_engine_cache_path": str(cache_dir),
            "trt_timing_cache_enable": True,
            "trt_timing_cache_path": str(cache_dir),
            "trt_max_workspace_size": 8 * 1024 * 1024 * 1024,
            "trt_builder_optimization_level": 2,
            "trt_profile_min_shapes": f"input:1x4x3072x{dim_t}",
            "trt_profile_opt_shapes": f"input:{opt_b}x4x3072x{dim_t}",
            "trt_profile_max_shapes": f"input:{max_b}x4x3072x{dim_t}",
        },
    )


def create_ort_session(model_path: Path, opts: Any) -> Any:
    """Create optimized ONNX Runtime InferenceSession with CUDA/DML tuning and CPU fallback."""
    if ort is None:
        raise RuntimeError("Thiếu thư viện onnxruntime.")
    providers = get_ort_providers()
    if "CUDAExecutionProvider" in providers and hasattr(ort, "preload_dlls"):
        try:
            ort.preload_dlls()
        except Exception:
            pass
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    opts.enable_cpu_mem_arena = True
    if "DmlExecutionProvider" in providers:
        opts.enable_mem_pattern = False

    session_providers: list[Any] = list(providers)
    if "CUDAExecutionProvider" in providers:
        cuda_opts = {
            "device_id": 0,
            "arena_extend_strategy": "kSameAsRequested",
            "cudnn_conv_algo_search": "HEURISTIC",
            "cudnn_conv_use_max_workspace": "1",
            "cudnn_conv1d_pad_to_nc1d": "1",
            "do_copy_in_default_stream": True,
        }
        cuda_tuned = [("CUDAExecutionProvider", cuda_opts), "CPUExecutionProvider"]
        trt_prov = _build_trt_provider(model_path)
        if trt_prov is not None and "TensorrtExecutionProvider" in ort.get_available_providers():
            try:
                sess = ort.InferenceSession(
                    str(model_path),
                    sess_options=opts,
                    providers=[trt_prov, ("CUDAExecutionProvider", cuda_opts), "CPUExecutionProvider"],
                )
                if "TensorrtExecutionProvider" in (sess.get_providers() or []):
                    return sess
            except Exception:
                pass
        fp16_path = _maybe_get_fp16_model(model_path)
        if fp16_path is not None:
            try:
                return ort.InferenceSession(str(fp16_path), sess_options=opts, providers=cuda_tuned)
            except Exception:
                try:
                    fp16_path.unlink(missing_ok=True)
                except OSError:
                    pass
        try:
            return ort.InferenceSession(str(model_path), sess_options=opts, providers=cuda_tuned)
        except Exception:
            session_providers = [
                (
                    "CUDAExecutionProvider",
                    {
                        "device_id": 0,
                        "arena_extend_strategy": "kSameAsRequested",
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
