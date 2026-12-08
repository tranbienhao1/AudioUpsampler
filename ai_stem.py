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
DEREVERB_MODEL_PATH = Path(__file__).with_name("models") / "Reverb_HQ_By_FoxJoy.onnx"
DEMUCS_MODEL_PATH = Path(__file__).with_name("models") / "htdemucs_fp16weights.onnx"
_DEMUCS_SOURCES = ("drums", "bass", "other", "vocals")
_DEMUCS_SAMPLES = int(7.8 * 44100)  # 343,980 samples
_SUBPROCESS_FLAGS = getattr(subprocess, "CREATE_NO_WINDOW", 0) if os.name == "nt" else 0
_DML_LOCK = threading.Lock()

_N_FFT = 7680
_HOP = 1024
_DIM_F = 3072
_DIM_T = 256
_COMPENSATE = 1.009
_DEREVERB_DIM_T = 512
_DEREVERB_COMPENSATE = 1.02
_DEREVERB_IS_REVERB_STEM = True
_CHUNK_SAMPLES = (_DIM_T - 1) * _HOP  # 261,120 samples (~5.92s @ 44.1 kHz)
_STEP_SAMPLES = (_CHUNK_SAMPLES * 3) // 4
_OVERLAP_SAMPLES = _CHUNK_SAMPLES - _STEP_SAMPLES


def is_available() -> bool:
    """Return True if numpy, onnxruntime, and models/Kim_Vocal_2.onnx are present."""
    return np is not None and ort is not None and STEM_MODEL_PATH.is_file()


def is_dereverb_available() -> bool:
    """Return True if numpy, onnxruntime, and models/Reverb_HQ_By_FoxJoy.onnx are present."""
    return np is not None and ort is not None and DEREVERB_MODEL_PATH.is_file()


def is_demucs_available() -> bool:
    """Return True if numpy, onnxruntime, and models/htdemucs_fp16weights.onnx are present."""
    return np is not None and ort is not None and DEMUCS_MODEL_PATH.is_file()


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


def _stft_stereo(wav_chunk: Any, win: Any, dim_t: int = _DIM_T) -> Any:
    """Compute (1, 4, dim_f, dim_t) STFT tensor for a ((dim_t - 1)*hop, 2) stereo chunk."""
    pad_half = _N_FFT // 2
    padded = np.pad(wav_chunk, ((pad_half, pad_half), (0, 0)), mode="reflect" if len(wav_chunk) > pad_half else "constant")
    planes = []
    for ch in range(2):
        frames = np.lib.stride_tricks.sliding_window_view(padded[:, ch], _N_FFT)[::_HOP]
        frames = frames[:dim_t] * win
        spec = np.fft.rfft(frames, n=_N_FFT, axis=1)[:, :_DIM_F].T  # (dim_f, dim_t)
        planes.append(spec.real.astype(np.float32))
        planes.append(spec.imag.astype(np.float32))
    return np.stack(planes, axis=0)[np.newaxis, ...]


def _istft_stereo(spec_4ch: Any, win: Any, out_len: int, batch_idx: int = 0, dim_t: int = _DIM_T) -> Any:
    """Reconstruct (out_len, 2) stereo PCM from (B, 4, dim_f, dim_t) tensor."""
    pad_half = _N_FFT // 2
    full_bins = _N_FFT // 2 + 1
    chunk_samples = (dim_t - 1) * _HOP
    total_padded = chunk_samples + _N_FFT
    win_sq = win * win
    out_lr = np.zeros((out_len, 2), dtype=np.float32)

    for ch in range(2):
        real = spec_4ch[batch_idx, ch * 2]
        imag = spec_4ch[batch_idx, ch * 2 + 1]
        full_spec = np.zeros((dim_t, full_bins), dtype=np.complex64)
        full_spec[:, :_DIM_F] = (real + 1j * imag).T
        time_frames = np.fft.irfft(full_spec, n=_N_FFT, axis=1).astype(np.float32) * win

        buf = np.zeros(total_padded, dtype=np.float32)
        norm = np.zeros(total_padded, dtype=np.float32)
        for i in range(dim_t):
            st = i * _HOP
            buf[st : st + _N_FFT] += time_frames[i]
            norm[st : st + _N_FFT] += win_sq
        valid = norm > 1e-8
        buf[valid] /= norm[valid]
        out_lr[:, ch] = buf[pad_half : pad_half + out_len]
    return out_lr


def _run_mdx_chunks(
    sess: Any,
    mix: Any,
    dim_t: int,
    compensate: float,
    label: str,
    cancel_event: threading.Event | None = None,
    progress_cb: Callable[[float, str], None] | None = None,
) -> Any:
    total_samples = len(mix)
    chunk_samples = (dim_t - 1) * _HOP
    step_samples = (chunk_samples * 3) // 4
    overlap_samples = chunk_samples - step_samples

    in_name = sess.get_inputs()[0].name
    out_name = sess.get_outputs()[0].name
    win = np.hanning(_N_FFT + 1)[:-1].astype(np.float32)

    pred_out = np.zeros((total_samples, 2), dtype=np.float32)
    fade_in = np.linspace(0.0, 1.0, overlap_samples, dtype=np.float32)[:, np.newaxis]
    fade_out = 1.0 - fade_in

    total_chunks = max(1, (max(0, total_samples - chunk_samples) + step_samples - 1) // step_samples + 1)
    pos = 0
    chunk_idx = 0
    batch_size = 2
    pending: list[tuple[int, int, int, Any]] = []

    def _flush_batch() -> None:
        nonlocal chunk_idx, batch_size
        if not pending:
            return
        if len(pending) > 1 and batch_size > 1:
            try:
                batch_in = np.concatenate([item[3] for item in pending], axis=0)
                with _DML_LOCK:
                    batch_out = sess.run([out_name], {in_name: batch_in})[0]
            except Exception:
                batch_size = 1
                batch_out = None
        else:
            batch_out = None

        for idx, (c_pos, c_end, c_len, spec_single) in enumerate(pending):
            if batch_out is not None:
                pred = _istft_stereo(batch_out, win, c_len, batch_idx=idx, dim_t=dim_t) * compensate
            else:
                with _DML_LOCK:
                    spec_out = sess.run([out_name], {in_name: spec_single})[0]
                pred = _istft_stereo(spec_out, win, c_len, batch_idx=0, dim_t=dim_t) * compensate

            if c_pos == 0:
                pred_out[c_pos:c_end] = pred
            else:
                ov = min(overlap_samples, c_len)
                pred_out[c_pos : c_pos + ov] = (
                    pred_out[c_pos : c_pos + ov] * fade_out[:ov] + pred[:ov] * fade_in[:ov]
                )
                if c_len > ov:
                    pred_out[c_pos + ov : c_end] = pred[ov:c_len]

            chunk_idx += 1
            if progress_cb:
                progress_cb(min(99.9, (chunk_idx / total_chunks) * 100.0), label)
        pending.clear()

    while pos < total_samples:
        if cancel_event and cancel_event.is_set():
            raise InterruptedError("Đã hủy")
        end = min(total_samples, pos + chunk_samples)
        seg = mix[pos:end]
        seg_len = len(seg)
        if seg_len < chunk_samples:
            seg = np.pad(seg, ((0, chunk_samples - seg_len), (0, 0)))

        spec_in = _stft_stereo(seg, win, dim_t=dim_t)
        pending.append((pos, end, seg_len, spec_in))
        if len(pending) >= batch_size or end >= total_samples:
            _flush_batch()

        if end >= total_samples:
            break
        pos += step_samples

    return pred_out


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
    pred = _run_mdx_chunks(_get_session(), mix, _DIM_T, _COMPENSATE, "StemAI", cancel_event, progress_cb)
    vocal_out = np.clip(pred, -1.0, 1.0)
    inst_out = np.clip(mix - vocal_out, -1.0, 1.0)
    return _encode_44k_wav(vocal_out, vocal_wav), _encode_44k_wav(inst_out, inst_wav)


@lru_cache(maxsize=1)
def _get_dereverb_session() -> Any:
    if not is_dereverb_available():
        raise RuntimeError(
            "Thiếu onnxruntime hoặc models/Reverb_HQ_By_FoxJoy.onnx để khử vang AI."
        )
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = min(4, os.cpu_count() or 1)
    opts.inter_op_num_threads = 1
    return _create_session(DEREVERB_MODEL_PATH, opts)


def run_dereverb(
    source: Path,
    dest_wav: Path,
    cancel_event: threading.Event | None = None,
    progress_cb: Callable[[float, str], None] | None = None,
) -> Path:
    """Remove room reverb/echo using Reverb_HQ_By_FoxJoy ONNX and write 44.1 kHz stereo WAV."""
    if not is_dereverb_available():
        raise RuntimeError(
            "Thiếu onnxruntime hoặc models/Reverb_HQ_By_FoxJoy.onnx để khử vang AI."
        )
    mix = _decode_44k_stereo(source)
    pred = _run_mdx_chunks(
        _get_dereverb_session(),
        mix,
        _DEREVERB_DIM_T,
        _DEREVERB_COMPENSATE,
        "DeReverb",
        cancel_event,
        progress_cb,
    )
    dry_out = np.clip(mix - pred, -1.0, 1.0) if _DEREVERB_IS_REVERB_STEM else np.clip(pred, -1.0, 1.0)
    return _encode_44k_wav(dry_out, dest_wav)


@lru_cache(maxsize=1)
def _get_demucs_session() -> Any:
    if not is_demucs_available():
        raise RuntimeError(
            "Thiếu onnxruntime hoặc models/htdemucs_fp16weights.onnx để chạy tách 4 lớp Demucs v4."
        )
    opts = ort.SessionOptions()
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    opts.intra_op_num_threads = min(4, os.cpu_count() or 1)
    opts.inter_op_num_threads = 1
    return ort.InferenceSession(
        str(DEMUCS_MODEL_PATH),
        sess_options=opts,
        providers=["CPUExecutionProvider"],
    )


def _make_demucs_window(n: int, overlap: int) -> Any:
    w = np.ones(n, dtype=np.float32)
    fade = np.linspace(0.0, 1.0, overlap, dtype=np.float32)
    w[:overlap] = fade
    w[-overlap:] = fade[::-1]
    return w


def separate_stems_demucs(
    source: Path,
    out_dir: Path,
    cancel_event: threading.Event | None = None,
    progress_cb: Callable[[float, str], None] | None = None,
) -> dict[str, Path]:
    """Separate source audio into 44.1 kHz stereo drums, bass, other, and vocals WAV files."""
    if not is_demucs_available():
        raise RuntimeError(
            "Thiếu onnxruntime hoặc models/htdemucs_fp16weights.onnx để chạy tách 4 lớp Demucs v4."
        )
    mix_lr = _decode_44k_stereo(source)
    mix = mix_lr.T  # (2, samples)
    total = mix.shape[1]
    sess = _get_demucs_session()
    in_name = sess.get_inputs()[0].name
    out_name = sess.get_outputs()[0].name

    overlap = _DEMUCS_SAMPLES // 4
    stride = _DEMUCS_SAMPLES - overlap
    n_chunks = max(1, (total + stride - 1) // stride)
    window = _make_demucs_window(_DEMUCS_SAMPLES, overlap)

    out = np.zeros((len(_DEMUCS_SOURCES), 2, total), dtype=np.float32)
    weight = np.zeros(total, dtype=np.float32)

    for i in range(n_chunks):
        if cancel_event and cancel_event.is_set():
            raise InterruptedError("Đã hủy")
        start = i * stride
        end = min(start + _DEMUCS_SAMPLES, total)
        chunk = mix[:, start:end]
        clen = end - start
        if clen < _DEMUCS_SAMPLES:
            chunk = np.pad(chunk, ((0, 0), (0, _DEMUCS_SAMPLES - clen)), mode="constant")
        x = chunk[np.newaxis, ...].astype(np.float32, copy=False)
        stems = sess.run([out_name], {in_name: x})[0][0]  # (4, 2, N)
        w = window[:clen]
        out[:, :, start:end] += stems[:, :, :clen] * w
        weight[start:end] += w
        if progress_cb:
            progress_cb(min(99.9, ((i + 1) / n_chunks) * 100.0), "Demucs4")

    out /= np.maximum(weight, 1e-8)
    out_dir.mkdir(parents=True, exist_ok=True)
    paths: dict[str, Path] = {}
    for idx, name in enumerate(_DEMUCS_SOURCES):
        stem_lr = np.clip(out[idx].T, -1.0, 1.0)
        paths[name] = _encode_44k_wav(stem_lr, out_dir / f"{name}.wav")
    return paths
