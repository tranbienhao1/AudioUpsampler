from __future__ import annotations

from functools import lru_cache
import os
from pathlib import Path
import shutil
import subprocess
import threading
from typing import Any, Callable

try:
    import numpy as np
    import onnxruntime as ort
except ImportError:  # pragma: no cover - optional runtime
    np = None  # type: ignore[assignment]
    ort = None  # type: ignore[assignment]

STEM_MODEL_PATH = Path(__file__).with_name("models") / "Kim_Vocal_2.onnx"
_SUBPROCESS_FLAGS = getattr(subprocess, "CREATE_NO_WINDOW", 0) if os.name == "nt" else 0

_N_FFT = 7680
_HOP = 1024
_DIM_F = 3072
_DIM_T = 256
_COMPENSATE = 1.009
_CHUNK_SAMPLES = (_DIM_T - 1) * _HOP  # 261,120 samples (~5.92s @ 44.1 kHz)
_STEP_SAMPLES = (_CHUNK_SAMPLES * 3) // 4
_OVERLAP_SAMPLES = _CHUNK_SAMPLES - _STEP_SAMPLES


def is_available() -> bool:
    """Return True if numpy, onnxruntime, and models/Kim_Vocal_2.onnx are present."""
    return np is not None and ort is not None and STEM_MODEL_PATH.is_file()


def _get_providers() -> list[str]:
    if ort is not None and "DmlExecutionProvider" in ort.get_available_providers():
        return ["DmlExecutionProvider", "CPUExecutionProvider"]
    return ["CPUExecutionProvider"]


def _create_session(model_path: Path, opts: Any) -> Any:
    providers = _get_providers()
    try:
        return ort.InferenceSession(
            str(model_path),
            sess_options=opts,
            providers=providers,
        )
    except Exception:
        if providers != ["CPUExecutionProvider"]:
            return ort.InferenceSession(
                str(model_path),
                sess_options=opts,
                providers=["CPUExecutionProvider"],
            )
        raise


@lru_cache(maxsize=1)
def _get_session() -> Any:
    if not is_available():
        raise RuntimeError(
            "Thiếu onnxruntime hoặc models/Kim_Vocal_2.onnx để chạy tách AI Vocal + Beat."
        )
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = min(4, os.cpu_count() or 1)
    opts.inter_op_num_threads = 1
    return _create_session(STEM_MODEL_PATH, opts)


def _decode_44k_stereo(source: Path) -> Any:
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise RuntimeError("Không tìm thấy FFmpeg trong PATH.")
    cmd = [
        ffmpeg, "-hide_banner", "-nostdin", "-v", "error",
        "-i", str(source), "-map", "0:a:0", "-vn",
        "-ar", "44100", "-ac", "2", "-f", "f32le", "pipe:1",
    ]
    res = subprocess.run(cmd, capture_output=True, creationflags=_SUBPROCESS_FLAGS)
    if res.returncode:
        msg = res.stderr.decode("utf-8", errors="replace").strip()
        raise RuntimeError(msg or "FFmpeg giải mã 44.1 kHz stereo cho StemAI thất bại")
    raw = np.frombuffer(res.stdout, dtype=np.float32)
    usable = (len(raw) // 2) * 2
    if usable == 0:
        raise ValueError("Tệp âm thanh rỗng, không thể tách stem")
    return raw[:usable].reshape(-1, 2)


def _encode_44k_wav(audio: Any, dest_wav: Path) -> Path:
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise RuntimeError("Không tìm thấy FFmpeg trong PATH.")
    dest_wav.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        ffmpeg, "-hide_banner", "-nostdin", "-y", "-v", "error",
        "-f", "f32le", "-ar", "44100", "-ac", "2", "-i", "pipe:0",
        "-c:a", "pcm_s24le", str(dest_wav),
    ]
    res = subprocess.run(
        cmd,
        input=np.asarray(audio, dtype=np.float32).tobytes(),
        capture_output=True,
        creationflags=_SUBPROCESS_FLAGS,
    )
    if res.returncode or not dest_wav.is_file():
        dest_wav.unlink(missing_ok=True)
        msg = res.stderr.decode("utf-8", errors="replace").strip()
        raise RuntimeError(msg or "FFmpeg ghi WAV stem thất bại")
    return dest_wav


def _stft_stereo(wav_chunk: Any, win: Any) -> Any:
    """Compute (1, 4, dim_f, dim_t) STFT tensor for a (_CHUNK_SAMPLES, 2) stereo chunk."""
    pad_half = _N_FFT // 2
    padded = np.pad(wav_chunk, ((pad_half, pad_half), (0, 0)), mode="reflect" if len(wav_chunk) > pad_half else "constant")
    planes = []
    for ch in range(2):
        frames = np.lib.stride_tricks.sliding_window_view(padded[:, ch], _N_FFT)[::_HOP]
        frames = frames[:_DIM_T] * win
        spec = np.fft.rfft(frames, n=_N_FFT, axis=1)[:, :_DIM_F].T  # (dim_f, dim_t)
        planes.append(spec.real.astype(np.float32))
        planes.append(spec.imag.astype(np.float32))
    return np.stack(planes, axis=0)[np.newaxis, ...]


def _istft_stereo(spec_4ch: Any, win: Any, out_len: int) -> Any:
    """Reconstruct (out_len, 2) stereo PCM from (1, 4, dim_f, dim_t) tensor."""
    pad_half = _N_FFT // 2
    full_bins = _N_FFT // 2 + 1
    total_padded = _CHUNK_SAMPLES + _N_FFT
    win_sq = win * win
    out_lr = np.zeros((out_len, 2), dtype=np.float32)

    for ch in range(2):
        real = spec_4ch[0, ch * 2]
        imag = spec_4ch[0, ch * 2 + 1]
        full_spec = np.zeros((_DIM_T, full_bins), dtype=np.complex64)
        full_spec[:, :_DIM_F] = (real + 1j * imag).T
        time_frames = np.fft.irfft(full_spec, n=_N_FFT, axis=1).astype(np.float32) * win

        buf = np.zeros(total_padded, dtype=np.float32)
        norm = np.zeros(total_padded, dtype=np.float32)
        for i in range(_DIM_T):
            st = i * _HOP
            buf[st : st + _N_FFT] += time_frames[i]
            norm[st : st + _N_FFT] += win_sq
        valid = norm > 1e-8
        buf[valid] /= norm[valid]
        out_lr[:, ch] = buf[pad_half : pad_half + out_len]
    return out_lr


def separate_stems(
    source: Path,
    vocal_wav: Path,
    inst_wav: Path,
    cancel_event: threading.Event | None = None,
    progress_cb: Callable[[float, str], None] | None = None,
) -> tuple[Path, Path]:
    """Separate source audio into 44.1 kHz stereo vocal and instrumental WAV files."""
    if not is_available():
        raise RuntimeError(
            "Thiếu onnxruntime hoặc models/Kim_Vocal_2.onnx để tách Vocal/Beat."
        )
    mix = _decode_44k_stereo(source)
    total_samples = len(mix)
    sess = _get_session()
    in_name = sess.get_inputs()[0].name
    out_name = sess.get_outputs()[0].name
    win = np.hanning(_N_FFT + 1)[:-1].astype(np.float32)

    vocal_out = np.zeros((total_samples, 2), dtype=np.float32)
    fade_in = np.linspace(0.0, 1.0, _OVERLAP_SAMPLES, dtype=np.float32)[:, np.newaxis]
    fade_out = 1.0 - fade_in

    total_chunks = max(1, (max(0, total_samples - _CHUNK_SAMPLES) + _STEP_SAMPLES - 1) // _STEP_SAMPLES + 1)
    pos = 0
    chunk_idx = 0
    while pos < total_samples:
        if cancel_event and cancel_event.is_set():
            raise InterruptedError("Đã hủy")
        end = min(total_samples, pos + _CHUNK_SAMPLES)
        seg = mix[pos:end]
        seg_len = len(seg)
        if seg_len < _CHUNK_SAMPLES:
            seg = np.pad(seg, ((0, _CHUNK_SAMPLES - seg_len), (0, 0)))

        spec_in = _stft_stereo(seg, win)
        spec_out = sess.run([out_name], {in_name: spec_in})[0]
        pred = _istft_stereo(spec_out, win, seg_len) * _COMPENSATE

        if pos == 0:
            vocal_out[pos:end] = pred
        else:
            ov = min(_OVERLAP_SAMPLES, seg_len)
            vocal_out[pos : pos + ov] = vocal_out[pos : pos + ov] * fade_out[:ov] + pred[:ov] * fade_in[:ov]
            if seg_len > ov:
                vocal_out[pos + ov : end] = pred[ov:seg_len]

        chunk_idx += 1
        if progress_cb:
            progress_cb(min(99.9, (chunk_idx / total_chunks) * 100.0), "StemAI")
        if end >= total_samples:
            break
        pos += _STEP_SAMPLES

    vocal_out = np.clip(vocal_out, -1.0, 1.0)
    inst_out = np.clip(mix - vocal_out, -1.0, 1.0)
    return _encode_44k_wav(vocal_out, vocal_wav), _encode_44k_wav(inst_out, inst_wav)
