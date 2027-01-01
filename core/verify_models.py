"""Verify all trainable ONNX models in models/ against exact tool I/O contracts."""

from __future__ import annotations

from pathlib import Path
import sys
import time

_CORE_DIR = str(Path(__file__).resolve().parent)
if _CORE_DIR not in sys.path:
    sys.path.insert(0, _CORE_DIR)

import numpy as np
try:
    import onnxruntime as ort
except ImportError:  # pragma: no cover - optional runtime in lightweight environments
    class _MissingOrt:
        class SessionOptions:
            pass

        @staticmethod
        def get_available_providers() -> list[str]:
            return []

    ort = _MissingOrt()  # type: ignore[assignment]

from ai_ort import create_ort_session, describe_accel

_MODELS_DIR = Path(__file__).resolve().parent.parent / "models"


def _build_specs() -> list[tuple[str, dict[str, np.ndarray], list[tuple[int, ...]]]]:
    rng = np.random.default_rng(0)
    return [
        (
            "apbwe.onnx",
            {
                "log_amp": rng.standard_normal((1, 513, 64), dtype=np.float32),
                "pha": rng.standard_normal((1, 513, 64), dtype=np.float32),
            },
            [(1, 513, 64), (1, 513, 64)],
        ),
        (
            "novasr.onnx",
            {"audio_16k": rng.standard_normal((1, 1, 16000), dtype=np.float32)},
            [(1, 1, 16000 * 3 - 4)],
        ),
        (
            "apollo.onnx",
            {"spec": rng.standard_normal((2, 442, 64, 2), dtype=np.float32)},
            [(2, 442, 64, 2)],
        ),
        (
            "flashsr.onnx",
            {"audio_values": rng.standard_normal((1, 16000), dtype=np.float32)},
            [(1, 16000 * 3)],
        ),
        (
            "gtcrn.onnx",
            {
                "mix": rng.standard_normal((1, 257, 1, 2), dtype=np.float32),
                "conv_cache": np.zeros((2, 1, 16, 16, 33), dtype=np.float32),
                "tra_cache": np.zeros((2, 3, 1, 1, 16), dtype=np.float32),
                "inter_cache": np.zeros((2, 1, 33, 16), dtype=np.float32),
            },
            [(1, 257, 1, 2), (2, 1, 16, 16, 33), (2, 3, 1, 1, 16), (2, 1, 33, 16)],
        ),
        (
            "Reverb_HQ_By_FoxJoy.onnx",
            {"input": rng.standard_normal((1, 4, 3072, 512), dtype=np.float32)},
            [(1, 4, 3072, 512)],
        ),
    ]


def verify_single_model(
    path: Path,
    feed: dict[str, np.ndarray],
    exp_shapes: list[tuple[int, ...]],
) -> tuple[str, float, float]:
    """Run one ONNX model, validate output finiteness & shape, and return (accel, size_mb, dt_ms)."""
    opts = ort.SessionOptions()
    t0 = time.perf_counter()
    sess = create_ort_session(path, opts)
    sess_inputs = sess.get_inputs()
    run_feed = (
        {sess_inputs[0].name: next(iter(feed.values()))}
        if len(feed) == 1 and len(sess_inputs) == 1
        else feed
    )
    outs = sess.run(None, run_feed)
    dt_ms = (time.perf_counter() - t0) * 1000.0
    for idx, arr in enumerate(outs):
        if not np.all(np.isfinite(arr)):
            raise RuntimeError(f"output #{idx} contains NaN/Inf")
        exp = tuple(exp_shapes[idx])
        got = tuple(arr.shape)
        if path.name == "novasr.onnx" and len(got) == 3 and got[:2] == exp[:2] and exp[2] <= got[2] <= exp[2] + 4:
            continue
        if got != exp:
            raise RuntimeError(f"output #{idx} shape {got} != {exp}")
    return describe_accel(sess.get_providers()), path.stat().st_size / (1024 * 1024), dt_ms


def main() -> int:
    print(f"Available ORT providers: {ort.get_available_providers()}")
    ok_all = True
    for name, feed, exp_shapes in _build_specs():
        path = _MODELS_DIR / name
        if not path.is_file():
            print(f"[SKIP] {name}: missing")
            continue
        try:
            accel, size_mb, dt_ms = verify_single_model(path, feed, exp_shapes)
            print(f"[PASS] {name:<26} | {size_mb:6.2f} MB | {accel:<16} | {dt_ms:6.1f} ms")
        except Exception as exc:
            ok_all = False
            print(f"[FAIL] {name:<26} | {exc}")
    return 0 if ok_all else 1


if __name__ == "__main__":
    sys.exit(main())
