from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
import gc
import math
import os
from pathlib import Path
import queue
import shutil
import struct
import subprocess
import sys
import threading
from typing import Any, Callable

from ai_ort import create_ort_session, get_ort_providers, has_gpu_provider, run_with_iobinding_safe
from pcm_stream import StreamingPcmReader, probe_duration_sec

try:
    import numpy as np
    import onnxruntime as ort
except ImportError:  # pragma: no cover - optional runtime
    np = None  # type: ignore[assignment]
    ort = None  # type: ignore[assignment]

FLASHSR_MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / "flashsr.onnx"
NOVASR_MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / "novasr.onnx"
APBWE_MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / "apbwe.onnx"
GTCRN_MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / "gtcrn.onnx"
_SUBPROCESS_FLAGS = getattr(subprocess, "CREATE_NO_WINDOW", 0) if os.name == "nt" else 0

_CHUNK_IN = 128000    # 8.0s at 16 kHz
_OVERLAP_IN = 4000    # 0.25s overlap at 16 kHz (12000 samples at 48 kHz)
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


def is_apbwe_available() -> bool:
    """Return True if onnxruntime, numpy, and models/apbwe.onnx are ready."""
    return np is not None and ort is not None and APBWE_MODEL_PATH.is_file()


def is_gtcrn_available() -> bool:
    """Return True if onnxruntime, numpy, and models/gtcrn.onnx are ready."""
    return np is not None and ort is not None and GTCRN_MODEL_PATH.is_file()


def _get_providers() -> list[str]:
    return get_ort_providers()


def _create_session(model_path: Path, opts: Any) -> Any:
    return create_ort_session(model_path, opts)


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


@lru_cache(maxsize=1)
def _get_apbwe_session() -> Any:
    if not is_apbwe_available():
        raise RuntimeError(
            "Thiếu onnxruntime hoặc models/apbwe.onnx để chạy Tái tạo Chi tiết (AP-BWE)."
        )
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = _CPU_THREADS
    opts.inter_op_num_threads = 1
    return _create_session(APBWE_MODEL_PATH, opts)


def release_sessions() -> None:
    """Release cached FlashSR/NovaSR/AP-BWE DirectML sessions to free VRAM for other AI models."""
    with _DML_LOCK:
        _get_session.cache_clear()
        _get_novasr_session.cache_clear()
        _get_apbwe_session.cache_clear()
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
    fade_in = (0.5 * (1.0 - np.cos(np.pi * np.linspace(0.0, 1.0, overlap_out, dtype=np.float32)))).astype(np.float32)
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
            if ch == 2:
                try:
                    total_in = len(work_channels[0])
                    target_out = total_in * _RATIO
                    out_lr = np.zeros((target_out, 2), dtype=np.float32)
                    ov_out = _OVERLAP_IN * _RATIO
                    f_in = (0.5 * (1.0 - np.cos(np.pi * np.linspace(0.0, 1.0, ov_out, dtype=np.float32))))[:, np.newaxis]
                    f_out = 1.0 - f_in
                    pos = 0
                    while pos < total_in:
                        if cancel_event and cancel_event.is_set():
                            raise InterruptedError("Đã hủy")
                        end = min(total_in, pos + _CHUNK_IN)
                        orig_len = end - pos
                        pad = max(0, _MIN_PAD_IN - orig_len)
                        seg_l = work_channels[0][pos:end]
                        seg_r = work_channels[1][pos:end]
                        if pad:
                            seg_l = np.pad(seg_l, (0, pad))
                            seg_r = np.pad(seg_r, (0, pad))
                        batch_in = np.stack([seg_l, seg_r], axis=0).astype(np.float32, copy=False)
                        preds = sess.run([out_name], {in_name: batch_in})[0][:, : orig_len * _RATIO]
                        pred_lr = preds.T
                        out_start = pos * _RATIO
                        out_end = min(target_out, out_start + len(pred_lr))
                        seg_len = out_end - out_start
                        if pos == 0:
                            out_lr[out_start:out_end] = pred_lr[:seg_len]
                        else:
                            ov = min(ov_out, seg_len)
                            out_lr[out_start : out_start + ov] = (
                                out_lr[out_start : out_start + ov] * f_out[:ov] + pred_lr[:ov] * f_in[:ov]
                            )
                            if seg_len > ov:
                                out_lr[out_start + ov : out_end] = pred_lr[ov:seg_len]
                        _tick()
                        _tick()
                        if end >= total_in:
                            break
                        pos += _STEP_IN
                    stacked = np.clip(out_lr, -1.0, 1.0)
                except InterruptedError:
                    raise
                except Exception:
                    done_chunks = 0
                    sr_channels = [
                        _infer_channel_chunked(sess, in_name, out_name, ch_data, cancel_event, _tick)
                        for ch_data in work_channels
                    ]
                    stacked = np.stack(sr_channels, axis=1)
            else:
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
    fade_in = (0.5 * (1.0 - np.cos(np.pi * np.linspace(0.0, 1.0, overlap_out, dtype=np.float32)))).astype(np.float32)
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


class _StreamingWavWriter:
    """Stream float32 chunks to 32-bit float RIFF WAV (fast) or FFmpeg RF64 (>3.5 GB)."""

    def __init__(
        self,
        dest_wav: Path,
        sample_rate: int,
        channels: int,
        expected_frames: int,
    ) -> None:
        self.dest_wav = dest_wav
        self.sample_rate = int(sample_rate)
        self.channels = int(channels)
        self.expected_frames = int(expected_frames)
        self._use_direct = (self.expected_frames * self.channels * 4) <= 3_500_000_000
        self._fh: Any = None
        self._proc: Any = None
        self._data_bytes = 0

    def __enter__(self) -> _StreamingWavWriter:
        self.dest_wav.parent.mkdir(parents=True, exist_ok=True)
        if self._use_direct:
            hdr = struct.pack(
                "<4sI4s4sIHHIIHH4sI",
                b"RIFF", 36, b"WAVE", b"fmt ", 16, 3,
                self.channels, self.sample_rate, self.sample_rate * self.channels * 4,
                self.channels * 4, 32, b"data", 0,
            )
            self._fh = open(self.dest_wav, "wb")
            self._fh.write(hdr)
            return self
        ffmpeg = shutil.which("ffmpeg")
        if not ffmpeg:
            raise RuntimeError("Không tìm thấy FFmpeg trong PATH.")
        cmd = [
            ffmpeg, "-hide_banner", "-nostdin", "-y", "-v", "error",
            "-f", "f32le", "-ar", str(self.sample_rate), "-ac", str(self.channels), "-i", "pipe:0",
            "-c:a", "pcm_s24le", "-rf64", "auto", str(self.dest_wav),
        ]
        self._proc = subprocess.Popen(
            cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE, creationflags=_SUBPROCESS_FLAGS
        )
        return self

    def write(self, arr: Any) -> None:
        if not len(arr):
            return
        raw = np.ascontiguousarray(np.clip(arr, -1.0, 1.0), dtype="<f4").tobytes()
        if self._use_direct:
            self._fh.write(raw)
            self._data_bytes += len(raw)
        else:
            assert self._proc.stdin is not None
            self._proc.stdin.write(raw)

    def finalize(self, min_bytes: int, err_label: str) -> Path:
        if self._use_direct:
            assert self._fh is not None
            self._fh.seek(4)
            self._fh.write(struct.pack("<I", 36 + self._data_bytes))
            self._fh.seek(40)
            self._fh.write(struct.pack("<I", self._data_bytes))
            self._fh.close()
            self._fh = None
            if not self.dest_wav.is_file() or self.dest_wav.stat().st_size < max(44, min_bytes):
                self.dest_wav.unlink(missing_ok=True)
                raise RuntimeError(f"Ghi WAV {err_label} thất bại hoặc tệp bị rỗng")
            return self.dest_wav

        assert self._proc is not None and self._proc.stdin is not None
        self._proc.stdin.close()
        err_bytes = self._proc.stderr.read() if self._proc.stderr is not None else b""
        self._proc.wait()
        err_msg = err_bytes.decode("utf-8", errors="replace").strip()
        if self._proc.returncode or not self.dest_wav.is_file() or self.dest_wav.stat().st_size < min_bytes:
            self.dest_wav.unlink(missing_ok=True)
            raise RuntimeError(err_msg or f"FFmpeg ghi WAV {err_label} thất bại hoặc tệp bị rỗng")
        return self.dest_wav

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        if exc_type is not None:
            if self._fh is not None:
                try:
                    self._fh.close()
                except Exception:
                    pass
                self._fh = None
            if self._proc is not None:
                try:
                    self._proc.kill()
                    self._proc.wait()
                except Exception:
                    pass
                self._proc = None
            self.dest_wav.unlink(missing_ok=True)


def _apply_neural_headroom(pcm: Any, ceiling: float = 0.8414) -> tuple[Any, float]:
    """Scale peak down to -1.5 dBFS before neural inference and return inverse restore factor."""
    if not len(pcm):
        return pcm, 1.0
    peak = float(np.max(np.abs(pcm)))
    if peak > ceiling:
        return (pcm * np.float32(ceiling / peak)).astype(np.float32, copy=False), peak / ceiling
    return pcm, 1.0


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
    dur_sec = probe_duration_sec(source)
    est_total_in = max(_CHUNK_IN, int(round(dur_sec * 16000.0))) if dur_sec > 0 else _CHUNK_IN * 4
    scale = np.float32(0.8414)
    inv_scale = np.float32(1.0 / 0.8414)

    sess = _get_novasr_session()
    in_name = sess.get_inputs()[0].name
    out_name = sess.get_outputs()[0].name
    cpu_sess: Any = None

    overlap_out = _OVERLAP_IN * _RATIO
    fade_in = (0.5 * (1.0 - np.cos(np.pi * np.linspace(0.0, 1.0, overlap_out, dtype=np.float32))))[:, np.newaxis]
    fade_out = 1.0 - fade_in
    total_chunks_est = max(1, (max(0, est_total_in - _CHUNK_IN) + _STEP_IN - 1) // _STEP_IN + 1)

    prev_tail: Any = None
    done_chunks = 0
    total_in_actual = 0
    using_cuda = "CUDAExecutionProvider" in (sess.get_providers() or [])
    cuda_batch = max(1, int(os.environ.get("AUDIO_CUDA_NOVASR_BATCH", "8")))

    def _get_cpu_sess() -> Any:
        nonlocal cpu_sess
        if cpu_sess is None:
            opts = ort.SessionOptions()
            opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            opts.intra_op_num_threads = _CPU_THREADS
            opts.inter_op_num_threads = 1
            cpu_sess = ort.InferenceSession(
                str(NOVASR_MODEL_PATH), sess_options=opts, providers=["CPUExecutionProvider"]
            )
        return cpu_sess

    def _commit_stereo(pred_lr: Any, is_last: bool) -> None:
        nonlocal prev_tail, done_chunks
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

        to_write = (to_write * inv_scale).astype(np.float32, copy=False)
        writer.write(to_write)
        done_chunks += 1
        if progress_cb:
            pct = min(99.9, (done_chunks / max(done_chunks, total_chunks_est)) * 100.0)
            progress_cb(pct, "NovaSR")

    with (
        StreamingPcmReader(source, sample_rate=16000, channels=ch) as reader,
        _StreamingWavWriter(dest_wav, 48000, ch, est_total_in * _RATIO) as writer,
    ):
        def _infer_seg(active_sess: Any, is_gpu: bool, seg: Any, pad: int, target_seg_out: int) -> Any:
            if ch == 2:
                try:
                    buf = np.pad(seg, ((0, pad), (0, 0)))
                    batch_in = np.ascontiguousarray(buf.T[:, np.newaxis, :], dtype=np.float32)
                    lock = _DML_LOCK if is_gpu else None
                    pr = run_with_iobinding_safe(active_sess, {in_name: batch_in}, [out_name], lock=lock)[0][:, 0, :target_seg_out]
                    return np.ascontiguousarray(pr.T, dtype=np.float32)
                except Exception:
                    pass
            cols = []
            lock = _DML_LOCK if is_gpu else None
            for c in range(ch):
                buf = np.pad(seg[:, c], (0, pad))
                pr = run_with_iobinding_safe(active_sess, {in_name: buf.reshape(1, 1, -1)}, [out_name], lock=lock)[0].reshape(-1)
                cols.append(pr[:target_seg_out])
            return np.stack(cols, axis=1).astype(np.float32, copy=False)

        def _run_cuda_batch(items: list[tuple[Any, int, int, bool]]) -> None:
            nonlocal cuda_batch
            if not items:
                return
            if len(items) == 1:
                seg_0, pad_0, tout_0, is_last_0 = items[0]
                if cpu_sess is None:
                    pred_lr = _infer_seg(sess, True, seg_0, pad_0, tout_0)
                    if not (bool(np.all(np.isfinite(pred_lr))) and (float(np.max(np.abs(pred_lr))) >= 1e-6 or float(np.max(np.abs(seg_0))) < 1e-4)):
                        pred_lr = _infer_seg(_get_cpu_sess(), False, seg_0, pad_0, tout_0)
                else:
                    pred_lr = _infer_seg(cpu_sess, False, seg_0, pad_0, tout_0)
                _commit_stereo(pred_lr, is_last_0)
                return

            if cpu_sess is not None:
                for seg_i, pad_i, tout_i, is_last_i in items:
                    _commit_stereo(_infer_seg(cpu_sess, False, seg_i, pad_i, tout_i), is_last_i)
                return

            try:
                batch_in = np.concatenate(
                    [np.ascontiguousarray(np.pad(seg_i, ((0, pad_i), (0, 0))).T[:, np.newaxis, :], dtype=np.float32) for seg_i, pad_i, _, _ in items],
                    axis=0,
                )
                with _DML_LOCK:
                    raw_out = sess.run([out_name], {in_name: batch_in})[0]
                for idx_i, (seg_i, _, tout_i, is_last_i) in enumerate(items):
                    pred_lr = np.ascontiguousarray(raw_out[idx_i * 2 : (idx_i + 1) * 2, 0, :tout_i].T, dtype=np.float32)
                    if not (bool(np.all(np.isfinite(pred_lr))) and (float(np.max(np.abs(pred_lr))) >= 1e-6 or float(np.max(np.abs(seg_i))) < 1e-4)):
                        pred_lr = _infer_seg(_get_cpu_sess(), False, seg_i, items[idx_i][1], tout_i)
                    _commit_stereo(pred_lr, is_last_i)
            except Exception:
                mid = len(items) // 2
                cuda_batch = max(1, mid)
                _run_cuda_batch(items[:mid])
                _run_cuda_batch(items[mid:])

        cuda_pending: list[tuple[Any, int, int, bool]] = []
        for _start_pos, seg_raw, is_last in reader.iter_chunks(_CHUNK_IN, _OVERLAP_IN, cancel_event=cancel_event):
            seg = (seg_raw * scale).astype(np.float32, copy=False)
            orig_len = len(seg)
            total_in_actual = reader.total_frames_read
            pad = max(4, _MIN_PAD_IN - orig_len)
            target_seg_out = orig_len * _RATIO

            if using_cuda and ch == 2 and cuda_batch > 1 and cpu_sess is None and orig_len == _CHUNK_IN and not is_last:
                cuda_pending.append((seg, pad, target_seg_out, False))
                if len(cuda_pending) >= cuda_batch:
                    _run_cuda_batch(cuda_pending)
                    cuda_pending.clear()
                continue

            if cuda_pending:
                _run_cuda_batch(cuda_pending)
                cuda_pending.clear()

            if cpu_sess is None:
                pred_lr = _infer_seg(sess, True, seg, pad, target_seg_out)
                seg_peak = float(np.max(np.abs(seg)))
                ok = bool(np.all(np.isfinite(pred_lr))) and (
                    float(np.max(np.abs(pred_lr))) >= 1e-6 or seg_peak < 1e-4
                )
                if not ok:
                    pred_lr = _infer_seg(_get_cpu_sess(), False, seg, pad, target_seg_out)
            else:
                pred_lr = _infer_seg(cpu_sess, False, seg, pad, target_seg_out)

            _commit_stereo(pred_lr, is_last)
            if is_last:
                break

        if cuda_pending:
            _run_cuda_batch(cuda_pending)
            cuda_pending.clear()

        return writer.finalize(max(1024, total_in_actual * _RATIO * ch * 2), "NovaSR")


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


_APBWE_NFFT = 1024
_APBWE_HOP = 80
_APBWE_WIN = 320
_APBWE_CHUNK = 384000    # 8.0s at 48 kHz (optimal for stereo batch=2 GPU throughput)
_APBWE_OVERLAP = 8000    # 0.167s overlap at 48 kHz
_APBWE_STEP = _APBWE_CHUNK - _APBWE_OVERLAP


@lru_cache(maxsize=2)
def _apbwe_padded_hann(win_length: int = _APBWE_WIN, n_fft: int = _APBWE_NFFT) -> Any:
    """Periodic Hann window centered inside n_fft matching torch.stft."""
    n = np.arange(win_length, dtype=np.float32)
    win = (0.5 * (1.0 - np.cos(2.0 * np.pi * n / float(win_length)))).astype(np.float32)
    if win_length == n_fft:
        return win
    out = np.zeros(n_fft, dtype=np.float32)
    pad_left = (n_fft - win_length) // 2
    out[pad_left : pad_left + win_length] = win
    return out


def _apbwe_stft(audio: Any) -> Any:
    """Torch-faithful STFT [513, frames] with center reflect padding."""
    x = np.asarray(audio, dtype=np.float32)
    win = _apbwe_padded_hann()
    x = np.pad(x, (_APBWE_NFFT // 2, _APBWE_NFFT // 2), mode="reflect")
    n_frames = 1 + (len(x) - _APBWE_NFFT) // _APBWE_HOP
    frames = np.lib.stride_tricks.as_strided(
        x,
        shape=(n_frames, _APBWE_NFFT),
        strides=(x.strides[0] * _APBWE_HOP, x.strides[0]),
    )
    return np.fft.rfft(frames * win, n=_APBWE_NFFT, axis=1).T.astype(np.complex64)


@lru_cache(maxsize=8)
def _apbwe_ola_norm(n_frames: int) -> Any:
    """Precomputed squared-Hann OLA normalization envelope for AP-BWE iSTFT."""
    pad_left = (_APBWE_NFFT - _APBWE_WIN) // 2
    w2_mid = (_apbwe_padded_hann() ** 2)[pad_left : pad_left + _APBWE_WIN]
    out_len = _APBWE_NFFT + _APBWE_HOP * (n_frames - 1)
    win_sq = np.zeros(out_len, dtype=np.float32)
    step_f = _APBWE_WIN // _APBWE_HOP  # 320 // 80 == 4 (exact)
    for p in range(step_f):
        cnt = (n_frames - 1 - p) // step_f + 1 if p < n_frames else 0
        if cnt > 0:
            st = pad_left + p * _APBWE_HOP
            win_sq[st : st + cnt * _APBWE_WIN] += np.tile(w2_mid, cnt)
    return np.where(win_sq > 1e-11, win_sq, 1.0).astype(np.float32)


def _apbwe_istft(spec: Any, length: int) -> Any:
    """Torch-faithful iSTFT with exact 4-phase squared-window OLA normalization."""
    win = _apbwe_padded_hann()
    pad_left = (_APBWE_NFFT - _APBWE_WIN) // 2
    n_frames = spec.shape[1]
    frames_mid = (np.fft.irfft(spec.T, n=_APBWE_NFFT, axis=1).astype(np.float32) * win)[
        :, pad_left : pad_left + _APBWE_WIN
    ]
    out_len = _APBWE_NFFT + _APBWE_HOP * (n_frames - 1)
    ola = np.zeros(out_len, dtype=np.float32)
    step_f = _APBWE_WIN // _APBWE_HOP  # 320 // 80 == 4 (exact)
    for p in range(step_f):
        grp = frames_mid[p::step_f]
        if len(grp):
            st = pad_left + p * _APBWE_HOP
            ola[st : st + len(grp) * _APBWE_WIN] += grp.ravel()
    ola /= _apbwe_ola_norm(n_frames)
    ola = ola[_APBWE_NFFT // 2 : len(ola) - _APBWE_NFFT // 2]
    if len(ola) > length:
        ola = ola[:length]
    elif len(ola) < length:
        ola = np.pad(ola, (0, length - len(ola)))
    return ola


def _remove_apbwe_hop_spurs(sig: Any, hop: int = _APBWE_HOP, sr: int = 48000) -> Any:
    """Clamp narrowband k * 600 Hz AP-BWE hop-rate carrier spurs above 13.2 kHz without notching."""
    n = len(sig)
    if n < 4096:
        return sig
    X = np.fft.rfft(np.asarray(sig, dtype=np.float32))
    mag = np.abs(X)
    df = sr / float(n)
    f_step = sr / float(hop)
    max_k = int((sr * 0.5 - 200.0) // f_step)
    for k in range(22, max_k + 1):
        f0 = k * f_step
        c_lo = max(1, int((f0 - 25.0) / df))
        c_hi = min(len(X) - 1, int((f0 + 25.0) / df) + 1)
        l_lo = max(1, int((f0 - 80.0) / df))
        l_hi = max(l_lo + 1, int((f0 - 30.0) / df))
        r_lo = min(len(X) - 2, int((f0 + 30.0) / df))
        r_hi = min(len(X) - 1, int((f0 + 80.0) / df))
        ref_parts = np.concatenate([mag[l_lo:l_hi], mag[r_lo:r_hi]])
        if not len(ref_parts):
            continue
        ref_rms = float(np.sqrt(np.mean(ref_parts * ref_parts))) + 1e-12
        sub_mag = mag[c_lo:c_hi]
        hot = sub_mag > (ref_rms * 1.5)
        if np.any(hot):
            idx = np.where(hot)[0] + c_lo
            X[idx] *= (ref_rms * 1.1) / mag[idx]
    return np.fft.irfft(X, n=n).astype(np.float32)


def _decode_apbwe_48k_f32(source: Path, channels: int) -> Any:
    """Decode audio via 12 kHz bandlimit -> 48 kHz interpolation expected by AP-BWE."""
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise RuntimeError("Không tìm thấy FFmpeg trong PATH.")
    ch = max(1, min(2, int(channels or 2)))
    cmd = [
        ffmpeg, "-hide_banner", "-nostdin", "-v", "error",
        "-i", str(source),
        "-map", "0:a:0", "-vn",
        "-af", "aresample=12000,aresample=48000",
        "-ac", str(ch), "-f", "f32le", "pipe:1",
    ]
    res = subprocess.run(cmd, capture_output=True, creationflags=_SUBPROCESS_FLAGS)
    if res.returncode:
        raise RuntimeError(res.stderr.decode("utf-8", errors="replace").strip() or "Decode AP-BWE thất bại")
    pcm = np.frombuffer(res.stdout, dtype=np.float32)
    frames = len(pcm) // ch
    if frames <= 0:
        raise RuntimeError("Không đọc được dữ liệu âm thanh đầu vào cho AP-BWE.")
    return pcm[: frames * ch].reshape(frames, ch).copy()


def run_apbwe(
    source: Path,
    dest_wav: Path,
    channels: int = 2,
    cancel_event: threading.Event | None = None,
    progress_cb: Callable[[float, str], None] | None = None,
    pcm_override: Any = None,
    gpu_ready_event: threading.Event | None = None,
) -> Path:
    """Stream AP-BWE ONNX amplitude-phase bandwidth extension -> 48 kHz WAV."""
    if not is_apbwe_available():
        raise RuntimeError(
            "Thiếu onnxruntime hoặc models/apbwe.onnx để chạy Tái tạo Chi tiết (AP-BWE)."
        )

    ch = max(1, min(2, int(channels or 2)))
    sess = _get_apbwe_session()
    in_names = [i.name for i in sess.get_inputs()]
    out_names = [o.name for o in sess.get_outputs()]
    cpu_sess: Any = None
    fade_in = (0.5 * (1.0 - np.cos(np.pi * np.linspace(0.0, 1.0, _APBWE_OVERLAP, dtype=np.float32))))[:, np.newaxis]
    fade_out = 1.0 - fade_in

    def _prep_seg_feats(seg: Any) -> tuple[int, list[tuple[Any, Any, int]]]:
        seg_len = len(seg)
        feats: list[tuple[Any, Any, int]] = []
        for c in range(ch):
            ch_sig = seg[:, c]
            pad_sig = np.pad(ch_sig, (0, _APBWE_NFFT - len(ch_sig))) if len(ch_sig) < _APBWE_NFFT else ch_sig
            spec = _apbwe_stft(pad_sig)
            log_amp = np.log(np.abs(spec) + 1e-4).astype(np.float32)[None]
            pha = np.angle(spec).astype(np.float32)[None]
            feats.append((log_amp, pha, len(pad_sig)))
        return seg_len, feats

    def _infer_raw(active_sess: Any, feats: list[tuple[Any, Any, int]], lock: threading.Lock | None = None) -> list[tuple[Any, Any, int]]:
        if len(feats) > 1 and all(f[0].shape == feats[0][0].shape for f in feats):
            batch_la = np.concatenate([f[0] for f in feats], axis=0)
            batch_pha = np.concatenate([f[1] for f in feats], axis=0)
            outs = run_with_iobinding_safe(active_sess, {in_names[0]: batch_la, in_names[1]: batch_pha}, out_names, lock=lock)
            return [(outs[0][c], outs[1][c], feats[c][2]) for c in range(len(feats))]
        raw_outs: list[tuple[Any, Any, int]] = []
        for log_amp, pha, pad_len in feats:
            outs = run_with_iobinding_safe(active_sess, {in_names[0]: log_amp, in_names[1]: pha}, out_names, lock=lock)
            raw_outs.append((outs[0][0], outs[1][0], pad_len))
        return raw_outs

    def _make_cpu_session() -> Any:
        opts = ort.SessionOptions()
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        opts.intra_op_num_threads = min(4, _CPU_THREADS)
        opts.inter_op_num_threads = 1
        return ort.InferenceSession(
            str(APBWE_MODEL_PATH), sess_options=opts, providers=["CPUExecutionProvider"]
        )

    dur_sec = probe_duration_sec(source) if pcm_override is None else 0.0
    want_headstart_decode = (
        pcm_override is not None
        or (
            gpu_ready_event is not None
            and not gpu_ready_event.is_set()
            and has_gpu_provider(sess.get_providers())
            and (dur_sec <= 0.0 or dur_sec <= 900.0)
        )
    )

    if not want_headstart_decode:
        est_total_in = max(_APBWE_CHUNK, int(round(dur_sec * 48000.0))) if dur_sec > 0 else _APBWE_CHUNK * 4
        total_chunks_est = max(1, (max(0, est_total_in - _APBWE_CHUNK) + _APBWE_STEP - 1) // _APBWE_STEP + 1)
        scale = np.float32(0.8414)
        inv_scale = np.float32(1.0 / 0.8414)
        prev_tail: Any = None
        done_chunks = 0
        total_in_actual = 0
        with (
            StreamingPcmReader(source, sample_rate=None, channels=ch, af="aresample=12000,aresample=48000") as reader,
            _StreamingWavWriter(dest_wav, 48000, ch, est_total_in) as writer,
        ):
            def _write_stream_chunk(raw_outs: list[tuple[Any, Any, int]], seg_len: int, is_last: bool, idx: int) -> None:
                nonlocal prev_tail
                cols = []
                for log_amp_wb, pha_wb, pad_len in raw_outs:
                    amp_wb = np.exp(np.clip(log_amp_wb, -20.0, 10.0))
                    com = (amp_wb * (np.cos(pha_wb) + 1j * np.sin(pha_wb))).astype(np.complex64)
                    cols.append(_remove_apbwe_hop_spurs(_apbwe_istft(com, length=pad_len)[:seg_len]))
                pred_lr = np.stack(cols, axis=1).astype(np.float32, copy=False)
                if prev_tail is None:
                    if is_last or len(pred_lr) <= _APBWE_OVERLAP:
                        to_write = pred_lr
                    else:
                        to_write = pred_lr[:-_APBWE_OVERLAP]
                        prev_tail = pred_lr[-_APBWE_OVERLAP:].copy()
                else:
                    ov = min(_APBWE_OVERLAP, len(pred_lr), len(prev_tail))
                    blended = prev_tail[:ov] * fade_out[:ov] + pred_lr[:ov] * fade_in[:ov]
                    rest = pred_lr[ov:]
                    if is_last or len(rest) <= _APBWE_OVERLAP:
                        to_write = np.concatenate([blended, rest], axis=0) if len(rest) else blended
                        prev_tail = None
                    else:
                        to_write = np.concatenate([blended, rest[:-_APBWE_OVERLAP]], axis=0)
                        prev_tail = rest[-_APBWE_OVERLAP:].copy()
                writer.write((to_write * inv_scale).astype(np.float32, copy=False))
                if progress_cb:
                    progress_cb(min(99.9, ((idx + 1) / max(idx + 1, total_chunks_est)) * 100.0), "AP-BWE")

            with ThreadPoolExecutor(max_workers=1) as post_ex:
                prev_post_fut: Any = None
                for _start_pos, seg_raw, is_last in reader.iter_chunks(_APBWE_CHUNK, _APBWE_OVERLAP, cancel_event=cancel_event):
                    seg = (seg_raw * scale).astype(np.float32, copy=False)
                    total_in_actual = reader.total_frames_read
                    seg_len, feats = _prep_seg_feats(seg)
                    if cpu_sess is None:
                        try:
                            raw_outs = _infer_raw(sess, feats, lock=_DML_LOCK)
                        except Exception:
                            stem_mod = sys.modules.get("ai_stem")
                            rel_fn = getattr(stem_mod, "release_mdx_session", None) if stem_mod else None
                            if callable(rel_fn):
                                try:
                                    rel_fn()
                                except Exception:
                                    pass
                            try:
                                raw_outs = _infer_raw(sess, feats, lock=_DML_LOCK)
                            except Exception:
                                raw_outs = []
                        ok = bool(raw_outs) and all(
                            bool(np.all(np.isfinite(la))) and bool(np.all(np.isfinite(ph)))
                            for la, ph, _ in raw_outs
                        )
                        if not ok:
                            cpu_sess = _make_cpu_session()
                            raw_outs = _infer_raw(cpu_sess, feats, lock=None)
                    else:
                        raw_outs = _infer_raw(cpu_sess, feats, lock=None)

                    if prev_post_fut is not None:
                        prev_post_fut.result()
                    prev_post_fut = post_ex.submit(_write_stream_chunk, raw_outs, seg_len, is_last, done_chunks)
                    done_chunks += 1
                    if is_last:
                        break
                if prev_post_fut is not None:
                    prev_post_fut.result()
            return writer.finalize(max(1024, total_in_actual * ch * 2), "AP-BWE")

    pcm = pcm_override if pcm_override is not None else _decode_apbwe_48k_f32(source, ch)
    pcm, inv_scale = _apply_neural_headroom(pcm)
    total_in = len(pcm)

    starts = list(range(0, max(1, total_in - _APBWE_CHUNK + 1), _APBWE_STEP))
    if not starts or (starts[-1] + _APBWE_CHUNK < total_in):
        last_start = starts[-1] + _APBWE_STEP if starts else 0
        if last_start < total_in:
            starts.append(last_start)
    total_chunks = len(starts)

    def _prep_chunk(c_pos: int) -> tuple[int, Any, int, list[tuple[Any, Any, int]]]:
        c_end = min(total_in, c_pos + _APBWE_CHUNK)
        seg = pcm[c_pos:c_end]
        seg_len, feats = _prep_seg_feats(seg)
        return c_end, seg, seg_len, feats

    prev_tail: Any = None
    use_headstart = (
        gpu_ready_event is not None
        and not gpu_ready_event.is_set()
        and has_gpu_provider(sess.get_providers())
        and total_chunks >= 4
    )
    with _StreamingWavWriter(dest_wav, 48000, ch, total_in) as writer:
        def _post_and_write(
            raw_outs: list[tuple[Any, Any, int]], seg_len: int, end: int, idx: int
        ) -> None:
            nonlocal prev_tail
            cols = []
            for log_amp_wb, pha_wb, pad_len in raw_outs:
                amp_wb = np.exp(np.clip(log_amp_wb, -20.0, 10.0))
                com = (amp_wb * (np.cos(pha_wb) + 1j * np.sin(pha_wb))).astype(np.complex64)
                cols.append(_remove_apbwe_hop_spurs(_apbwe_istft(com, length=pad_len)[:seg_len]))
            pred_lr = np.stack(cols, axis=1).astype(np.float32, copy=False)

            is_last = end >= total_in
            if prev_tail is None:
                if is_last or len(pred_lr) <= _APBWE_OVERLAP:
                    to_write = pred_lr
                else:
                    to_write = pred_lr[:-_APBWE_OVERLAP]
                    prev_tail = pred_lr[-_APBWE_OVERLAP:].copy()
            else:
                ov = min(_APBWE_OVERLAP, len(pred_lr), len(prev_tail))
                blended = prev_tail[:ov] * fade_out[:ov] + pred_lr[:ov] * fade_in[:ov]
                rest = pred_lr[ov:]
                if is_last or len(rest) <= _APBWE_OVERLAP:
                    to_write = np.concatenate([blended, rest], axis=0) if len(rest) else blended
                    prev_tail = None
                else:
                    to_write = np.concatenate([blended, rest[:-_APBWE_OVERLAP]], axis=0)
                    prev_tail = rest[-_APBWE_OVERLAP:].copy()

            if inv_scale != 1.0:
                to_write = (to_write * np.float32(inv_scale)).astype(np.float32, copy=False)
            writer.write(to_write)
            if progress_cb:
                progress_cb(min(99.9, ((idx + 1) / total_chunks) * 100.0), "AP-BWE")

        if use_headstart:
            assert gpu_ready_event is not None
            cpu_sess = _make_cpu_session()
            work_q: queue.Queue[tuple[int, int]] = queue.Queue()
            for idx, c_pos in enumerate(starts):
                work_q.put((idx, c_pos))

            results_buf: dict[int, tuple[list[tuple[Any, Any, int]], int, int]] = {}
            worker_err: list[BaseException] = []
            buf_cond = threading.Condition()

            def _cpu_headstart_worker() -> None:
                while not gpu_ready_event.is_set():
                    if cancel_event and cancel_event.is_set():
                        with buf_cond:
                            if not worker_err:
                                worker_err.append(InterruptedError("Đã hủy"))
                            buf_cond.notify_all()
                        return
                    try:
                        idx, c_pos = work_q.get_nowait()
                    except queue.Empty:
                        return
                    try:
                        end, _seg, seg_len, feats = _prep_chunk(c_pos)
                        raw_outs = _infer_raw(cpu_sess, feats)
                        with buf_cond:
                            results_buf[idx] = (raw_outs, seg_len, end)
                            buf_cond.notify_all()
                    except BaseException as exc:
                        with buf_cond:
                            worker_err.append(exc)
                            buf_cond.notify_all()
                        return

            def _gpu_takeover_worker() -> None:
                while not gpu_ready_event.is_set():
                    if cancel_event and cancel_event.is_set():
                        return
                    if work_q.empty():
                        return
                    gpu_ready_event.wait(timeout=0.1)

                gpu_dead = False
                while True:
                    if cancel_event and cancel_event.is_set():
                        with buf_cond:
                            if not worker_err:
                                worker_err.append(InterruptedError("Đã hủy"))
                            buf_cond.notify_all()
                        return
                    try:
                        idx, c_pos = work_q.get_nowait()
                    except queue.Empty:
                        return
                    try:
                        end, _seg, seg_len, feats = _prep_chunk(c_pos)
                        raw_outs: list[tuple[Any, Any, int]] = []
                        if not gpu_dead:
                            try:
                                with _DML_LOCK:
                                    raw_outs = _infer_raw(sess, feats)
                            except Exception:
                                stem_mod = sys.modules.get("ai_stem")
                                rel_fn = getattr(stem_mod, "release_mdx_session", None) if stem_mod else None
                                if callable(rel_fn):
                                    try:
                                        rel_fn()
                                    except Exception:
                                        pass
                                try:
                                    with _DML_LOCK:
                                        raw_outs = _infer_raw(sess, feats)
                                except Exception:
                                    raw_outs = []
                            ok = bool(raw_outs) and all(
                                bool(np.all(np.isfinite(la))) and bool(np.all(np.isfinite(ph)))
                                for la, ph, _ in raw_outs
                            )
                            if not ok:
                                gpu_dead = True
                                raw_outs = _infer_raw(cpu_sess, feats)
                        else:
                            raw_outs = _infer_raw(cpu_sess, feats)

                        with buf_cond:
                            results_buf[idx] = (raw_outs, seg_len, end)
                            buf_cond.notify_all()
                    except BaseException as exc:
                        with buf_cond:
                            worker_err.append(exc)
                            buf_cond.notify_all()
                        return

            with ThreadPoolExecutor(max_workers=2) as pool:
                f_cpu = pool.submit(_cpu_headstart_worker)
                f_gpu = pool.submit(_gpu_takeover_worker)
                for write_idx in range(total_chunks):
                    if cancel_event and cancel_event.is_set():
                        raise InterruptedError("Đã hủy")
                    with buf_cond:
                        while write_idx not in results_buf and not worker_err:
                            buf_cond.wait(timeout=0.2)
                            if cancel_event and cancel_event.is_set():
                                raise InterruptedError("Đã hủy")
                        if worker_err:
                            raise worker_err[0]
                        raw_outs, seg_len, end = results_buf.pop(write_idx)
                    _post_and_write(raw_outs, seg_len, end, write_idx)
                f_cpu.result()
                f_gpu.result()
        else:
            with ThreadPoolExecutor(max_workers=1) as prep_ex, ThreadPoolExecutor(max_workers=1) as post_ex:
                next_fut = prep_ex.submit(_prep_chunk, starts[0])
                prev_post_fut: Any = None
                for idx, _ in enumerate(starts):
                    if cancel_event and cancel_event.is_set():
                        raise InterruptedError("Đã hủy")
                    end, seg, seg_len, feats = next_fut.result()
                    if idx + 1 < total_chunks:
                        next_fut = prep_ex.submit(_prep_chunk, starts[idx + 1])

                    if cpu_sess is None:
                        try:
                            with _DML_LOCK:
                                raw_outs = _infer_raw(sess, feats)
                        except Exception:
                            stem_mod = sys.modules.get("ai_stem")
                            rel_fn = getattr(stem_mod, "release_mdx_session", None) if stem_mod else None
                            if callable(rel_fn):
                                try:
                                    rel_fn()
                                except Exception:
                                    pass
                            try:
                                with _DML_LOCK:
                                    raw_outs = _infer_raw(sess, feats)
                            except Exception:
                                raw_outs = []

                        ok = bool(raw_outs) and all(
                            bool(np.all(np.isfinite(la))) and bool(np.all(np.isfinite(ph)))
                            for la, ph, _ in raw_outs
                        )
                        if not ok:
                            cpu_sess = _make_cpu_session()
                            raw_outs = _infer_raw(cpu_sess, feats)
                    else:
                        raw_outs = _infer_raw(cpu_sess, feats)

                    if prev_post_fut is not None:
                        prev_post_fut.result()
                    prev_post_fut = post_ex.submit(_post_and_write, raw_outs, seg_len, end, idx)

                if prev_post_fut is not None:
                    prev_post_fut.result()

        return writer.finalize(max(1024, total_in * ch * 2), "AP-BWE")
