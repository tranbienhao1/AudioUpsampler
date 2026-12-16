from __future__ import annotations

from functools import lru_cache
import os
from pathlib import Path
import shutil
import subprocess
from typing import Any

try:
    import numpy as np
    import onnxruntime as ort
except ImportError:  # pragma: no cover - optional runtime
    np = None  # type: ignore[assignment]
    ort = None  # type: ignore[assignment]

DNSMOS_MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / "dnsmos_sig_bak_ovr.onnx"
_SUBPROCESS_FLAGS = getattr(subprocess, "CREATE_NO_WINDOW", 0) if os.name == "nt" else 0
_SR = 16000
_WIN_SAMPLES = 144160  # 9.01s @ 16 kHz required by sig_bak_ovr.onnx

# Official microsoft/DNS-Challenge P.835 polynomial score mappings
_P_OVR = (-0.06766283, 1.11546468, 0.04602535)
_P_SIG = (-0.08397278, 1.22083953, 0.0052439)
_P_BAK = (-0.13166888, 1.60915514, -0.39604546)


def is_available() -> bool:
    """Return True if onnxruntime, numpy, and models/dnsmos_sig_bak_ovr.onnx are ready."""
    return np is not None and ort is not None and DNSMOS_MODEL_PATH.is_file()


@lru_cache(maxsize=1)
def _get_session() -> Any:
    if not is_available():
        raise RuntimeError("Thiếu onnxruntime hoặc models/dnsmos_sig_bak_ovr.onnx.")
    opts = ort.SessionOptions()
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    opts.intra_op_num_threads = 2
    opts.inter_op_num_threads = 1
    return ort.InferenceSession(str(DNSMOS_MODEL_PATH), sess_options=opts, providers=["CPUExecutionProvider"])


def _decode_16k_mono(source: Path) -> Any:
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise RuntimeError("Không tìm thấy FFmpeg trong PATH.")
    cmd = [
        ffmpeg, "-hide_banner", "-nostdin", "-v", "error",
        "-i", str(source), "-vn", "-sn", "-dn",
        "-af", f"aresample={_SR}", "-ac", "1",
        "-f", "f32le", "-acodec", "pcm_f32le", "pipe:1",
    ]
    res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, creationflags=_SUBPROCESS_FLAGS)
    if res.returncode != 0 or not res.stdout:
        return np.zeros(_WIN_SAMPLES, dtype=np.float32)
    n = len(res.stdout) // 4
    return np.frombuffer(res.stdout[: n * 4], dtype="<f4").copy()


def _poly2(coeffs: tuple[float, float, float], x: float) -> float:
    return float(coeffs[0] * x * x + coeffs[1] * x + coeffs[2])


def score_audio(source: Path, max_windows: int = 3) -> dict[str, float]:
    """Compute perceptual DNSMOS P.835 quality scores: sig, bak, ovr (1.0 - 5.0)."""
    if not is_available():
        return {}
    pcm = _decode_16k_mono(source)
    if len(pcm) == 0:
        return {}

    # Normalize peak slightly if extremely quiet/hot so DNSMOS stays well-conditioned
    peak = float(np.max(np.abs(pcm)))
    if peak > 1e-5:
        pcm = pcm * min(1.0, 0.9 / peak) if peak > 0.95 else pcm

    n = len(pcm)
    if n <= _WIN_SAMPLES:
        reps = int(np.ceil(_WIN_SAMPLES / max(1, n)))
        win = np.tile(pcm, reps)[:_WIN_SAMPLES]
        batch = win[np.newaxis, :].astype(np.float32)
    else:
        k = max(1, min(int(max_windows), n // _WIN_SAMPLES))
        if k == 1:
            starts = [(n - _WIN_SAMPLES) // 2]
        else:
            starts = [int(round(i * (n - _WIN_SAMPLES) / (k - 1))) for i in range(k)]
        batch = np.stack([pcm[s : s + _WIN_SAMPLES] for s in starts], axis=0).astype(np.float32)

    sess = _get_session()
    in_name = sess.get_inputs()[0].name
    out_name = sess.get_outputs()[0].name
    raw = sess.run([out_name], {in_name: batch})[0]  # (N, 3)

    sig_raw = float(np.mean(raw[:, 0]))
    bak_raw = float(np.mean(raw[:, 1]))
    ovr_raw = float(np.mean(raw[:, 2]))

    sig = max(1.0, min(5.0, _poly2(_P_SIG, sig_raw)))
    bak = max(1.0, min(5.0, _poly2(_P_BAK, bak_raw)))
    ovr = max(1.0, min(5.0, _poly2(_P_OVR, ovr_raw)))
    return {
        "sig": round(sig, 2),
        "bak": round(bak, 2),
        "ovr": round(ovr, 2),
    }
