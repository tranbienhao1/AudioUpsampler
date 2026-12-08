from __future__ import annotations

from functools import lru_cache
import gc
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

FLASHSR_MODEL_PATH = Path(__file__).with_name("models") / "flashsr.onnx"
NOVASR_MODEL_PATH = Path(__file__).with_name("models") / "novasr.onnx"
GTCRN_MODEL_PATH = Path(__file__).with_name("models") / "gtcrn.onnx"
_SUBPROCESS_FLAGS = getattr(subprocess, "CREATE_NO_WINDOW", 0) if os.name == "nt" else 0

_CHUNK_IN = 64000     # 4.0s at 16 kHz
_OVERLAP_IN = 4000    # 0.25s overlap at 16 kHz
_STEP_IN = _CHUNK_IN - _OVERLAP_IN
_RATIO = 3            # 16 kHz -> 48 kHz
_MIN_PAD_IN = 1600    # minimum safe chunk length for FlashSR STFT

_GTCRN_NFFT = 512
_GTCRN_HOP = 256
_DML_LOCK = threading.Lock()
_CPU_THREADS = max(4, (os.cpu_count() or 4) - 2)


def is_available() -> bool:
    """Return True if onnxruntime, numpy, and models/flashsr.onnx are ready."""
    return np is not None and ort is not None and FLASHSR_MODEL_PATH.is_file()


def is_novasr_available() -> bool:
    """Return True if onnxruntime, numpy, and models/novasr.onnx are ready."""
    return np is not None and ort is not None and NOVASR_MODEL_PATH.is_file()


def is_gtcrn_available() -> bool:
    """Return True if onnxruntime, numpy, and models/gtcrn.onnx are ready."""
    return np is not None and ort is not None and GTCRN_MODEL_PATH.is_file()


def _get_providers() -> list[str]:
    if ort is not None and "DmlExecutionProvider" in ort.get_available_providers():
        return ["DmlExecutionProvider", "CPUExecutionProvider"]
    return ["CPUExecutionProvider"]


def _create_session(model_path: Path, opts: Any) -> Any:
    providers = _get_providers()
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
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
            "Thiếu onnxruntime hoặc models/flashsr.onnx để chạy Tái tạo AI (FlashSR)."
        )
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = _CPU_THREADS
    opts.inter_op_num_threads = 1
    return _create_session(FLASHSR_MODEL_PATH, opts)


@lru_cache(maxsize=1)
def _get_novasr_session() -> Any:
    if not is_novasr_available():
        raise RuntimeError(
            "Thiếu onnxruntime hoặc models/novasr.onnx để chạy Tái tạo AI Siêu tốc (NovaSR)."
        )
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = _CPU_THREADS
    opts.inter_op_num_threads = 1
    return _create_session(NOVASR_MODEL_PATH, opts)


def release_sessions() -> None:
    """Release cached FlashSR/NovaSR DirectML sessions to free VRAM for other AI models."""
    with _DML_LOCK:
        _get_session.cache_clear()
        _get_novasr_session.cache_clear()
        gc.collect()


@lru_cache(maxsize=1)
def _get_gtcrn_session() -> Any:
    if not is_gtcrn_available():
        raise RuntimeError(
            "Thiếu onnxruntime hoặc models/gtcrn.onnx để chạy khử nhiễu AI GTCRN."
        )
    opts = ort.SessionOptions()
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    opts.intra_op_num_threads = _CPU_THREADS
    opts.inter_op_num_threads = 1
    return ort.InferenceSession(
        str(GTCRN_MODEL_PATH),
        sess_options=opts,
        providers=["CPUExecutionProvider"],
    )


def _decode_16k_f32(source: Path, channels: int, pre_clean: bool = True) -> Any:
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise RuntimeError("Không tìm thấy FFmpeg trong PATH.")
    cmd = [
        ffmpeg, "-hide_banner", "-nostdin", "-v", "error",
        "-i", str(source), "-map", "0:a:0", "-vn",
    ]
    if pre_clean:
        cmd += ["-af", "highpass=f=25:poles=2,afftdn=nr=16:nf=-26:tn=1"]
    cmd += ["-ar", "16000", "-ac", str(channels), "-f", "f32le", "pipe:1"]
    res = subprocess.run(cmd, capture_output=True, creationflags=_SUBPROCESS_FLAGS)
    if res.returncode:
        msg = res.stderr.decode("utf-8", errors="replace").strip()
        raise RuntimeError(msg or "FFmpeg giải mã 16 kHz cho AI thất bại")
    raw = np.frombuffer(res.stdout, dtype=np.float32)
    usable = (len(raw) // channels) * channels
    if usable == 0:
        raise ValueError("Tệp âm thanh rỗng, không thể chạy AI")
    return raw[:usable].reshape(-1, channels)


def _encode_wav(audio: Any, dest_wav: Path, channels: int, sample_rate: int = 48000) -> Path:
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise RuntimeError("Không tìm thấy FFmpeg trong PATH.")
    dest_wav.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        ffmpeg, "-hide_banner", "-nostdin", "-y", "-v", "error",
        "-f", "f32le", "-ar", str(sample_rate), "-ac", str(channels), "-i", "pipe:0",
        "-c:a", "pcm_s24le", "-rf64", "auto", str(dest_wav),
    ]
    arr = np.ascontiguousarray(audio, dtype=np.float32)
    min_bytes = max(1024, len(arr) * channels * 2)
    proc = subprocess.Popen(
        cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE, creationflags=_SUBPROCESS_FLAGS
    )
    err_msg = ""
    try:
        assert proc.stdin is not None
        block = 65536
        for start in range(0, len(arr), block):
            proc.stdin.write(arr[start : start + block].tobytes())
        proc.stdin.close()
        err_bytes = proc.stderr.read() if proc.stderr is not None else b""
        proc.wait()
        err_msg = err_bytes.decode("utf-8", errors="replace").strip()
    except Exception:
        proc.kill()
        proc.wait()
        dest_wav.unlink(missing_ok=True)
        raise
    if proc.returncode or not dest_wav.is_file() or dest_wav.stat().st_size < min_bytes:
        dest_wav.unlink(missing_ok=True)
        raise RuntimeError(err_msg or "FFmpeg ghi WAV từ AI thất bại hoặc tệp WAV bị rỗng")
    return dest_wav


def _denoise_channel_gtcrn(
    mono_16k: Any,
    cancel_event: threading.Event | None = None,
    progress_cb: Callable[[float], None] | None = None,
) -> Any:
    """Run streaming 512-pt STFT GTCRN speech/audio denoising on one 16 kHz channel."""
    sess = _get_gtcrn_session()
    win = np.sqrt(np.hanning(_GTCRN_NFFT + 1)[:-1].astype(np.float32))
    orig_len = len(mono_16k)
    padded = np.pad(mono_16k.astype(np.float32, copy=False), (_GTCRN_HOP, _GTCRN_NFFT))
    num_frames = (len(padded) - _GTCRN_NFFT) // _GTCRN_HOP + 1

    conv_cache = np.zeros((2, 1, 16, 16, 33), dtype=np.float32)
    tra_cache = np.zeros((2, 3, 1, 1, 16), dtype=np.float32)
    inter_cache = np.zeros((2, 1, 33, 16), dtype=np.float32)

    out = np.zeros(len(padded), dtype=np.float32)
    norm = np.zeros(len(padded), dtype=np.float32)
    win_sq = win * win
    out_names = ["enh", "conv_cache_out", "tra_cache_out", "inter_cache_out"]

    report_every = max(1, num_frames // 25)
    for idx in range(num_frames):
        if cancel_event and cancel_event.is_set():
            raise InterruptedError("Đã hủy")
        start = idx * _GTCRN_HOP
        frame = padded[start : start + _GTCRN_NFFT] * win
        spec = np.fft.rfft(frame, n=_GTCRN_NFFT)
        mix = np.stack([spec.real, spec.imag], axis=-1).astype(np.float32)
        mix = mix[np.newaxis, :, np.newaxis, :]  # (1, 257, 1, 2)

        enh, conv_cache, tra_cache, inter_cache = sess.run(
            out_names,
            {
                "mix": mix,
                "conv_cache": conv_cache,
                "tra_cache": tra_cache,
                "inter_cache": inter_cache,
            },
        )
        enh_spec = enh[0, :, 0, 0] + 1j * enh[0, :, 0, 1]
        recon = np.fft.irfft(enh_spec, n=_GTCRN_NFFT).astype(np.float32) * win
        out[start : start + _GTCRN_NFFT] += recon
        norm[start : start + _GTCRN_NFFT] += win_sq

        if progress_cb and (idx % report_every == 0 or idx == num_frames - 1):
            progress_cb((idx + 1) / num_frames)

    valid = norm > 1e-8
    out[valid] /= norm[valid]
    trimmed = out[_GTCRN_HOP : _GTCRN_HOP + orig_len]
    return np.clip(trimmed, -1.0, 1.0)


def _infer_channel_chunked(
    sess: Any,
    in_name: str,
    out_name: str,
    mono: Any,
    cancel_event: threading.Event | None,
    on_chunk_done: Callable[[], None] | None,
) -> Any:
    total_in = len(mono)
    target_out = total_in * _RATIO

    if total_in <= _CHUNK_IN:
        pad = max(0, _MIN_PAD_IN - total_in)
        buf = np.pad(mono, (0, pad)) if pad else mono
        pred = sess.run([out_name], {in_name: buf[np.newaxis, :]})[0].squeeze(0)
        if on_chunk_done:
            on_chunk_done()
        return np.clip(pred[:target_out], -1.0, 1.0)

    out = np.zeros(target_out, dtype=np.float32)
    overlap_out = _OVERLAP_IN * _RATIO
    fade_in = np.linspace(0.0, 1.0, overlap_out, dtype=np.float32)
    fade_out = 1.0 - fade_in

    pos = 0
    while pos < total_in:
        if cancel_event and cancel_event.is_set():
            raise InterruptedError("Đã hủy")
        end = min(total_in, pos + _CHUNK_IN)
        chunk = mono[pos:end]
        orig_len = len(chunk)
        pad = max(0, _MIN_PAD_IN - orig_len)
        if pad:
            chunk = np.pad(chunk, (0, pad))

        pred = sess.run([out_name], {in_name: chunk[np.newaxis, :]})[0].squeeze(0)
        pred = pred[: orig_len * _RATIO]

        out_start = pos * _RATIO
        out_end = min(target_out, out_start + len(pred))
        seg_len = out_end - out_start

        if pos == 0:
            out[out_start:out_end] = pred[:seg_len]
        else:
            ov = min(overlap_out, seg_len)
            out[out_start : out_start + ov] = (
                out[out_start : out_start + ov] * fade_out[:ov] + pred[:ov] * fade_in[:ov]
            )
            if seg_len > ov:
                out[out_start + ov : out_end] = pred[ov:seg_len]

        if on_chunk_done:
            on_chunk_done()
        if end >= total_in:
            break
        pos += _STEP_IN

    return np.clip(out, -1.0, 1.0)


def run_neural_restore(
    source: Path,
    dest_wav: Path,
    channels: int = 2,
    use_gtcrn: bool = True,
    use_flashsr: bool = True,
    cancel_event: threading.Event | None = None,
    progress_cb: Callable[[float, str], None] | None = None,
) -> tuple[Path, int]:
    """Run GTCRN AI denoising and/or FlashSR 48 kHz super-resolution into dest_wav."""
    if use_gtcrn and not is_gtcrn_available():
        use_gtcrn = False
    if use_flashsr and not is_available():
        raise RuntimeError(
            "Thiếu onnxruntime hoặc models/flashsr.onnx để chạy Tái tạo AI (FlashSR)."
        )
    if not use_gtcrn and not use_flashsr:
        raise RuntimeError("Không có mô hình AI nào khả dụng.")

    ch = max(1, min(2, int(channels or 2)))
    pcm = _decode_16k_f32(source, ch, pre_clean=not use_gtcrn)
    work_channels = [pcm[:, c] for c in range(ch)]

    if use_gtcrn:
        gt_weight = 0.5 if use_flashsr else 1.0
        cleaned: list[Any] = []
        for c_idx, ch_data in enumerate(work_channels):
            def _on_gt(frac: float, ci: int = c_idx) -> None:
                if progress_cb:
                    overall = ((ci + frac) / ch) * gt_weight * 100.0
                    progress_cb(min(99.9, overall), "GTCRN")

            cleaned.append(_denoise_channel_gtcrn(ch_data, cancel_event, _on_gt))
        work_channels = cleaned

    if use_flashsr:
        sess = _get_session()
        in_name = sess.get_inputs()[0].name
        out_name = sess.get_outputs()[0].name
        num_samples = len(work_channels[0])
        chunks_per_ch = max(1, (max(0, num_samples - _CHUNK_IN) + _STEP_IN - 1) // _STEP_IN + 1)
        total_chunks = chunks_per_ch * ch
        done_chunks = 0
        sr_base = 50.0 if use_gtcrn else 0.0
        sr_span = 50.0 if use_gtcrn else 100.0

        def _tick() -> None:
            nonlocal done_chunks
            done_chunks += 1
            if progress_cb:
                pct = sr_base + (done_chunks / total_chunks) * sr_span
                progress_cb(min(99.9, pct), "FlashSR")

        with _DML_LOCK:
            sr_channels = [
                _infer_channel_chunked(sess, in_name, out_name, ch_data, cancel_event, _tick)
                for ch_data in work_channels
            ]
        stacked = np.stack(sr_channels, axis=1)
        return _encode_wav(stacked, dest_wav, ch, sample_rate=48000), 48000

    stacked = np.stack(work_channels, axis=1)
    return _encode_wav(stacked, dest_wav, ch, sample_rate=16000), 16000


def _infer_novasr_channel(
    sess: Any,
    in_name: str,
    out_name: str,
    mono: Any,
    cancel_event: threading.Event | None,
    on_chunk_done: Callable[[], None] | None,
) -> Any:
    """Run NovaSR (16 kHz -> 48 kHz, output length 3*N-4) with overlap-add."""
    total_in = len(mono)
    target_out = total_in * _RATIO
    out = np.zeros(target_out, dtype=np.float32)
    overlap_out = _OVERLAP_IN * _RATIO
    fade_in = np.linspace(0.0, 1.0, overlap_out, dtype=np.float32)
    fade_out = 1.0 - fade_in

    pos = 0
    while pos < total_in:
        if cancel_event and cancel_event.is_set():
            raise InterruptedError("Đã hủy")
        end = min(total_in, pos + _CHUNK_IN)
        chunk = mono[pos:end]
        orig_len = len(chunk)
        # Pad right by at least 4 samples (and ensure >= _MIN_PAD_IN) so 3*len-4 >= orig_len*3
        pad = max(4, _MIN_PAD_IN - orig_len)
        buf = np.pad(chunk, (0, pad))
        pred = sess.run([out_name], {in_name: buf.reshape(1, 1, -1)})[0].reshape(-1)
        pred = pred[: orig_len * _RATIO]

        out_start = pos * _RATIO
        out_end = min(target_out, out_start + len(pred))
        seg_len = out_end - out_start

        if pos == 0:
            out[out_start:out_end] = pred[:seg_len]
        else:
            ov = min(overlap_out, seg_len)
            out[out_start : out_start + ov] = (
                out[out_start : out_start + ov] * fade_out[:ov] + pred[:ov] * fade_in[:ov]
            )
            if seg_len > ov:
                out[out_start + ov : out_end] = pred[ov:seg_len]

        if on_chunk_done:
            on_chunk_done()
        if end >= total_in:
            break
        pos += _STEP_IN

    return np.clip(out, -1.0, 1.0)


def run_novasr(
    source: Path,
    dest_wav: Path,
    channels: int = 2,
    cancel_event: threading.Event | None = None,
    progress_cb: Callable[[float, str], None] | None = None,
) -> Path:
    """Stream NovaSR ONNX (~10x realtime on DirectML, low RAM) 16 kHz -> 48 kHz WAV."""
    if not is_novasr_available():
        raise RuntimeError(
            "Thiếu onnxruntime hoặc models/novasr.onnx để chạy Tái tạo AI Siêu tốc (NovaSR)."
        )
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise RuntimeError("Không tìm thấy FFmpeg trong PATH.")

    ch = max(1, min(2, int(channels or 2)))
    pcm = _decode_16k_f32(source, ch, pre_clean=False)
    total_in = len(pcm)

    sess = _get_novasr_session()
    in_name = sess.get_inputs()[0].name
    out_name = sess.get_outputs()[0].name
    cpu_sess: Any = None

    overlap_out = _OVERLAP_IN * _RATIO
    fade_in = np.linspace(0.0, 1.0, overlap_out, dtype=np.float32)[:, np.newaxis]
    fade_out = 1.0 - fade_in
    total_chunks = max(1, (max(0, total_in - _CHUNK_IN) + _STEP_IN - 1) // _STEP_IN + 1)

    dest_wav.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        ffmpeg, "-hide_banner", "-nostdin", "-y", "-v", "error",
        "-f", "f32le", "-ar", "48000", "-ac", str(ch), "-i", "pipe:0",
        "-c:a", "pcm_s24le", "-rf64", "auto", str(dest_wav),
    ]
    proc = subprocess.Popen(
        cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE, creationflags=_SUBPROCESS_FLAGS
    )

    prev_tail: Any = None
    done_chunks = 0
    pos = 0
    err_msg = ""
    try:
        assert proc.stdin is not None
        while pos < total_in:
            if cancel_event and cancel_event.is_set():
                raise InterruptedError("Đã hủy")
            end = min(total_in, pos + _CHUNK_IN)
            seg = pcm[pos:end]
            orig_len = len(seg)
            pad = max(4, _MIN_PAD_IN - orig_len)
            target_seg_out = orig_len * _RATIO

            def _infer_seg(active_sess: Any) -> Any:
                cols = []
                for c in range(ch):
                    buf = np.pad(seg[:, c], (0, pad))
                    pr = active_sess.run([out_name], {in_name: buf.reshape(1, 1, -1)})[0].reshape(-1)
                    cols.append(pr[:target_seg_out])
                return np.stack(cols, axis=1).astype(np.float32, copy=False)

            if cpu_sess is None:
                with _DML_LOCK:
                    pred_lr = _infer_seg(sess)
                seg_peak = float(np.max(np.abs(seg)))
                ok = bool(np.all(np.isfinite(pred_lr))) and (
                    float(np.max(np.abs(pred_lr))) >= 1e-6 or seg_peak < 1e-4
                )
                if not ok:
                    opts = ort.SessionOptions()
                    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
                    opts.intra_op_num_threads = _CPU_THREADS
                    opts.inter_op_num_threads = 1
                    cpu_sess = ort.InferenceSession(
                        str(NOVASR_MODEL_PATH), sess_options=opts, providers=["CPUExecutionProvider"]
                    )
                    pred_lr = _infer_seg(cpu_sess)
            else:
                pred_lr = _infer_seg(cpu_sess)

            is_last = end >= total_in
            if prev_tail is None:
                if is_last or len(pred_lr) <= overlap_out:
                    to_write = pred_lr
                else:
                    to_write = pred_lr[:-overlap_out]
                    prev_tail = pred_lr[-overlap_out:].copy()
            else:
                ov = min(overlap_out, len(pred_lr), len(prev_tail))
                blended = prev_tail[:ov] * fade_out[:ov] + pred_lr[:ov] * fade_in[:ov]
                rest = pred_lr[ov:]
                if is_last or len(rest) <= overlap_out:
                    to_write = np.concatenate([blended, rest], axis=0) if len(rest) else blended
                    prev_tail = None
                else:
                    to_write = np.concatenate([blended, rest[:-overlap_out]], axis=0)
                    prev_tail = rest[-overlap_out:].copy()

            if len(to_write):
                proc.stdin.write(np.ascontiguousarray(np.clip(to_write, -1.0, 1.0), dtype=np.float32).tobytes())

            done_chunks += 1
            if progress_cb:
                progress_cb(min(99.9, (done_chunks / total_chunks) * 100.0), "NovaSR")
            if is_last:
                break
            pos += _STEP_IN

        proc.stdin.close()
        err_bytes = proc.stderr.read() if proc.stderr is not None else b""
        proc.wait()
        err_msg = err_bytes.decode("utf-8", errors="replace").strip()
    except Exception:
        proc.kill()
        proc.wait()
        dest_wav.unlink(missing_ok=True)
        raise

    min_bytes = max(1024, total_in * _RATIO * ch * 2)
    if proc.returncode or not dest_wav.is_file() or dest_wav.stat().st_size < min_bytes:
        dest_wav.unlink(missing_ok=True)
        raise RuntimeError(err_msg or "FFmpeg ghi WAV NovaSR thất bại hoặc tệp bị rỗng")
    return dest_wav


def run_flashsr(
    source: Path,
    dest_wav: Path,
    channels: int = 2,
    cancel_event: threading.Event | None = None,
    progress_cb: Callable[[float, str], None] | None = None,
) -> Path:
    """Backward-compatible helper running FlashSR ONNX."""
    out_path, _ = run_neural_restore(
        source=source,
        dest_wav=dest_wav,
        channels=channels,
        use_gtcrn=False,
        use_flashsr=True,
        cancel_event=cancel_event,
        progress_cb=progress_cb,
    )
    return out_path
