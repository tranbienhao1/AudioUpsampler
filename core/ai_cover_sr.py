from __future__ import annotations

from functools import lru_cache
import gc
import os
from pathlib import Path
import shutil
import subprocess
import threading
from typing import Any

from ai_ort import create_ort_session

try:
    import numpy as np
    import onnxruntime as ort
except ImportError:  # pragma: no cover - optional runtime
    np = None  # type: ignore[assignment]
    ort = None  # type: ignore[assignment]

ESRGAN_MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / "realesrgan_x4_fp16.onnx"
_SUBPROCESS_FLAGS = getattr(subprocess, "CREATE_NO_WINDOW", 0) if os.name == "nt" else 0
_DML_LOCK = threading.Lock()
_TILE = 256
_PAD = 16


def is_available() -> bool:
    """Return True if onnxruntime, numpy, and models/realesrgan_x4_fp16.onnx are ready."""
    return np is not None and ort is not None and ESRGAN_MODEL_PATH.is_file()


@lru_cache(maxsize=1)
def _get_session() -> Any:
    if not is_available():
        raise RuntimeError("Thiếu onnxruntime hoặc models/realesrgan_x4_fp16.onnx.")
    opts = ort.SessionOptions()
    return create_ort_session(ESRGAN_MODEL_PATH, opts)


def clear_cache() -> None:
    _get_session.cache_clear()
    gc.collect()


def _probe_image_size(img_path: Path, ffprobe: str) -> tuple[int, int]:
    res = subprocess.run(
        [ffprobe, "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=width,height", "-of", "csv=p=0:s=x", str(img_path)],
        capture_output=True, text=True, encoding="utf-8", errors="replace", creationflags=_SUBPROCESS_FLAGS,
    )
    txt = (res.stdout or "").strip().splitlines()[0] if res.stdout else ""
    if "x" not in txt:
        raise ValueError(f"Không đọc được kích thước ảnh: {img_path.name}")
    w_s, h_s = txt.split("x", 1)
    return int(w_s), int(h_s)


def upscale_cover_4x(
    src_img: Path,
    dst_jpg: Path,
    *,
    max_edge: int = 3840,
    ffmpeg: str | None = None,
    ffprobe: str | None = None,
) -> bool:
    """Upscale cover art 4x with Real-ESRGAN ONNX (tiled), then fit <= max_edge high-quality 4:4:4 JPEG."""
    if not is_available() or not src_img.is_file():
        return False
    ffmpeg_exe = ffmpeg or shutil.which("ffmpeg")
    ffprobe_exe = ffprobe or shutil.which("ffprobe")
    if not ffmpeg_exe or not ffprobe_exe:
        return False

    try:
        w, h = _probe_image_size(src_img, ffprobe_exe)
    except Exception:
        return False
    if w <= 0 or h <= 0:
        return False

    # If already >= 2048px on long edge, avoid redundant 4x AI pass
    if max(w, h) >= 2048:
        return False

    dec = subprocess.run(
        [ffmpeg_exe, "-hide_banner", "-nostdin", "-v", "error", "-i", str(src_img), "-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1"],
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, creationflags=_SUBPROCESS_FLAGS,
    )
    expected = w * h * 3
    if dec.returncode != 0 or len(dec.stdout) < expected:
        return False

    img_u8 = np.frombuffer(dec.stdout[:expected], dtype=np.uint8).reshape(h, w, 3)
    img_f16 = (img_u8.astype(np.float32) / 255.0).astype(np.float16)

    sess = _get_session()
    in_name = sess.get_inputs()[0].name
    out_name = sess.get_outputs()[0].name
    cpu_sess: Any = None

    out_h, out_w = h * 4, w * 4
    out_rgb = np.zeros((out_h, out_w, 3), dtype=np.float32)

    tiles_y = (h + _TILE - 1) // _TILE
    tiles_x = (w + _TILE - 1) // _TILE

    for ty in range(tiles_y):
        for tx in range(tiles_x):
            x0 = tx * _TILE
            y0 = ty * _TILE
            x1 = min(x0 + _TILE, w)
            y1 = min(y0 + _TILE, h)

            ix0 = max(x0 - _PAD, 0)
            iy0 = max(y0 - _PAD, 0)
            ix1 = min(x1 + _PAD, w)
            iy1 = min(y1 + _PAD, h)

            patch = img_f16[iy0:iy1, ix0:ix1, :]  # (ph, pw, 3)
            inp = np.ascontiguousarray(np.transpose(patch, (2, 0, 1))[np.newaxis, ...], dtype=np.float16)

            pred = None
            if cpu_sess is None:
                try:
                    with _DML_LOCK:
                        pred = sess.run([out_name], {in_name: inp})[0]
                    if not np.all(np.isfinite(pred)):
                        pred = None
                except Exception:
                    pred = None
                if pred is None:
                    opts = ort.SessionOptions()
                    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
                    cpu_sess = ort.InferenceSession(str(ESRGAN_MODEL_PATH), sess_options=opts, providers=["CPUExecutionProvider"])
                    pred = cpu_sess.run([out_name], {in_name: inp})[0]
            else:
                pred = cpu_sess.run([out_name], {in_name: inp})[0]

            pred_hwc = np.transpose(np.clip(pred[0].astype(np.float32), 0.0, 1.0), (1, 2, 0))
            cx0 = (x0 - ix0) * 4
            cy0 = (y0 - iy0) * 4
            cx1 = cx0 + (x1 - x0) * 4
            cy1 = cy0 + (y1 - y0) * 4
            out_rgb[y0 * 4 : y1 * 4, x0 * 4 : x1 * 4, :] = pred_hwc[cy0:cy1, cx0:cx1, :]

    out_u8 = np.rint(np.clip(out_rgb, 0.0, 1.0) * 255.0).astype(np.uint8)
    vf = f"scale='if(gte(iw,ih),min(iw,{max_edge}),-2)':'if(gte(iw,ih),-2,min(ih,{max_edge}))':flags=lanczos"
    dst_jpg.parent.mkdir(parents=True, exist_ok=True)
    enc = subprocess.run(
        [
            ffmpeg_exe, "-hide_banner", "-nostdin", "-y", "-v", "error",
            "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{out_w}x{out_h}", "-i", "pipe:0",
            "-vf", vf, "-pix_fmt", "yuvj444p", "-q:v", "2", str(dst_jpg),
        ],
        input=out_u8.tobytes(), capture_output=True, creationflags=_SUBPROCESS_FLAGS,
    )
    ok = enc.returncode == 0 and dst_jpg.is_file() and dst_jpg.stat().st_size > 0
    clear_cache()
    return ok
