from __future__ import annotations

import csv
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

YAMNET_MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / "yamnet.onnx"
YAMNET_CLASS_MAP_PATH = Path(__file__).resolve().parent.parent / "models" / "yamnet_class_map.csv"
_SUBPROCESS_FLAGS = getattr(subprocess, "CREATE_NO_WINDOW", 0) if os.name == "nt" else 0
_SR = 16000


def is_available() -> bool:
    """Return True if onnxruntime, numpy, yamnet.onnx, and yamnet_class_map.csv are ready."""
    return (
        np is not None
        and ort is not None
        and YAMNET_MODEL_PATH.is_file()
        and YAMNET_CLASS_MAP_PATH.is_file()
    )


@lru_cache(maxsize=1)
def _load_class_names() -> list[str]:
    names: list[str] = []
    with open(YAMNET_CLASS_MAP_PATH, "r", encoding="utf-8", errors="replace") as fh:
        reader = csv.reader(fh)
        next(reader, None)  # skip header
        for row in reader:
            if len(row) >= 3:
                names.append(row[2])
    return names


@lru_cache(maxsize=1)
def _get_session() -> Any:
    if not is_available():
        raise RuntimeError("Thiếu onnxruntime hoặc models/yamnet.onnx để phân loại âm thanh.")
    opts = ort.SessionOptions()
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    opts.intra_op_num_threads = max(2, min(4, (os.cpu_count() or 4) // 2))
    opts.inter_op_num_threads = 1
    return ort.InferenceSession(str(YAMNET_MODEL_PATH), sess_options=opts, providers=["CPUExecutionProvider"])


def _decode_16k_mono_slice(source: Path, max_sec: float = 30.0, duration_sec: float = 0.0) -> Any:
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise RuntimeError("Không tìm thấy FFmpeg trong PATH.")
    if duration_sec > 45.0:
        chunks = []
        for frac in (0.25, 0.50, 0.75):
            ss = max(0.0, duration_sec * frac - 5.0)
            cmd = [
                ffmpeg, "-hide_banner", "-nostdin", "-v", "error",
                "-ss", f"{ss:.1f}", "-t", "10.0",
                "-i", str(source), "-vn", "-sn", "-dn",
                "-af", f"aresample={_SR}", "-ac", "1",
                "-f", "f32le", "-acodec", "pcm_f32le", "pipe:1",
            ]
            res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, creationflags=_SUBPROCESS_FLAGS)
            if res.returncode == 0 and res.stdout:
                n = len(res.stdout) // 4
                chunks.append(np.frombuffer(res.stdout[: n * 4], dtype="<f4").copy())
        return np.concatenate(chunks) if chunks else np.zeros(0, dtype=np.float32)

    cmd = [
        ffmpeg, "-hide_banner", "-nostdin", "-v", "error",
        "-i", str(source), "-vn", "-sn", "-dn",
        "-t", f"{max_sec:.1f}",
        "-af", f"aresample={_SR}", "-ac", "1",
        "-f", "f32le", "-acodec", "pcm_f32le", "pipe:1",
    ]
    res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, creationflags=_SUBPROCESS_FLAGS)
    if res.returncode != 0 or not res.stdout:
        return np.zeros(0, dtype=np.float32)
    n = len(res.stdout) // 4
    return np.frombuffer(res.stdout[: n * 4], dtype="<f4").copy()


def classify_audio(source: Path, max_sec: float = 30.0, duration_sec: float = 0.0) -> dict[str, Any]:
    """Classify audio content (speech vs classical/piano vs EDM/rock/hiphop/pop) using YAMNet ONNX."""
    if not is_available():
        return {}
    pcm = _decode_16k_mono_slice(source, max_sec=max_sec, duration_sec=duration_sec)
    if len(pcm) < _SR:
        return {}
    peak = float(np.max(np.abs(pcm)))
    if peak > 1e-5:
        pcm = (pcm / peak * 0.9).astype(np.float32)

    sess = _get_session()
    in_name = sess.get_inputs()[0].name
    out_name = sess.get_outputs()[0].name
    frame_scores = sess.run([out_name], {in_name: pcm.astype(np.float32)})[0]  # (F, 521)
    if frame_scores.ndim != 2 or len(frame_scores) == 0:
        return {}

    mean_scores = np.mean(frame_scores, axis=0)
    names = _load_class_names()

    def _max_idx(indices: tuple[int, ...]) -> float:
        return max((float(mean_scores[i]) for i in indices if i < len(mean_scores)), default=0.0)

    speech_score = _max_idx((0, 1, 5, 65))
    singing_score = _max_idx((24, 29, 30, 249))
    music_score = _max_idx((132, 133))
    classical_score = _max_idx((148, 232, 138, 228, 230, 248))
    edm_score = _max_idx((234, 235, 238, 239, 240, 242, 269))
    rock_score = _max_idx((214, 216, 218, 219, 136))
    hiphop_score = _max_idx((212, 158))
    pop_score = _max_idx((211,))
    applause_live_score = _max_idx((66, 67, 68, 69, 494))

    top_idx = np.argsort(mean_scores)[::-1][:5]
    top_tags = [
        (names[int(i)] if int(i) < len(names) else f"class_{int(i)}", round(float(mean_scores[int(i)]), 3))
        for i in top_idx
    ]
    top_names_set = {t[0] for t in top_tags[:3]}

    is_speech_only = bool(speech_score > 0.35 and music_score < 0.12 and singing_score < 0.10)
    is_acoustic_classical = bool(
        singing_score < 0.08
        and classical_score >= 0.12
        and edm_score < 0.05
        and rock_score < 0.05
        and hiphop_score < 0.05
        and pop_score < 0.05
    )

    if is_speech_only:
        genre_hint = "speech"
    elif is_acoustic_classical:
        genre_hint = "classical_acoustic"
    else:
        candidates = {
            "electronic": edm_score,
            "rock": rock_score,
            "hiphop": hiphop_score,
            "pop": pop_score,
            "vocal": singing_score,
        }
        best_g, best_v = max(candidates.items(), key=lambda kv: kv[1])
        genre_hint = best_g if best_v >= 0.04 else "music"

    is_instrumental_only = bool(music_score >= 0.15 and singing_score < 0.04 and speech_score < 0.08)
    is_live_recording = bool(applause_live_score >= 0.08)

    return {
        "genre_hint": genre_hint,
        "is_speech_only": is_speech_only,
        "is_acoustic_classical": is_acoustic_classical,
        "is_instrumental_only": is_instrumental_only,
        "is_live_recording": is_live_recording,
        "speech_score": round(speech_score, 3),
        "music_score": round(music_score, 3),
        "singing_score": round(singing_score, 3),
        "classical_score": round(classical_score, 3),
        "edm_score": round(edm_score, 3),
        "applause_live_score": round(applause_live_score, 3),
        "top_tags": top_tags,
    }
