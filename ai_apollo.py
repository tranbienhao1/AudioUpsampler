from __future__ import annotations

from functools import lru_cache
import gc
import os
from pathlib import Path
import shutil
import struct
import subprocess
import threading
import time
from typing import Any, Callable

try:
    import numpy as np
    import onnxruntime as ort
except ImportError:  # pragma: no cover - optional runtime
    np = None  # type: ignore[assignment]
    ort = None  # type: ignore[assignment]

APOLLO_MODEL_PATH = Path(__file__).with_name("models") / "apollo.onnx"
_SUBPROCESS_FLAGS = getattr(subprocess, "CREATE_NO_WINDOW", 0) if os.name == "nt" else 0

_SR = 44100
_NFFT = 882
_HOP = 441
_CHUNK = 88200   # 2.0 s at 44.1 kHz (T=201 frames)
_OVERLAP = 4410  # 0.10 s overlap for seamless chunk crossfade
_STEP = _CHUNK - _OVERLAP
_DML_LOCK = threading.Lock()
_CPU_THREADS = max(4, (os.cpu_count() or 4) - 2)

_HANN_WIN = (
    (0.5 - 0.5 * np.cos(2.0 * np.pi * np.arange(_NFFT, dtype=np.float64) / _NFFT)).astype(np.float32)
    if np is not None
    else None
)


def is_available() -> bool:
    """Return True if onnxruntime, numpy, and models/apollo.onnx are ready."""
    return np is not None and ort is not None and APOLLO_MODEL_PATH.is_file()


def _get_providers() -> list[str]:
    if ort is not None and "DmlExecutionProvider" in ort.get_available_providers():
        return ["DmlExecutionProvider", "CPUExecutionProvider"]
    return ["CPUExecutionProvider"]


@lru_cache(maxsize=1)
def _get_apollo_session() -> Any:
    if not is_available():
        raise RuntimeError(
            "Thiếu onnxruntime hoặc models/apollo.onnx để chạy Phục hồi Nhạc Nén AI (Apollo)."
        )
    opts = ort.SessionOptions()
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    opts.enable_mem_pattern = False
    providers = _get_providers()
    try:
        return ort.InferenceSession(str(APOLLO_MODEL_PATH), sess_options=opts, providers=providers)
    except Exception:
        if providers != ["CPUExecutionProvider"]:
            return ort.InferenceSession(
                str(APOLLO_MODEL_PATH), sess_options=opts, providers=["CPUExecutionProvider"]
            )
        raise


def clear_apollo_cache() -> None:
    """Release cached Apollo ONNX Runtime session to free RAM/VRAM."""
    _get_apollo_session.cache_clear()
    gc.collect()


def _decode_44k_f32(source: Path) -> Any:
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise RuntimeError("Không tìm thấy FFmpeg trong PATH.")
    cmd = [
        ffmpeg, "-hide_banner", "-nostdin", "-v", "error",
        "-i", str(source),
        "-vn", "-sn", "-dn",
        "-af", "aresample=44100",
        "-ac", "2",
        "-f", "f32le", "-acodec", "pcm_f32le", "pipe:1",
    ]
    res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, creationflags=_SUBPROCESS_FLAGS)
    if res.returncode != 0 or not res.stdout:
        err = res.stderr.decode("utf-8", errors="replace").strip()
        raise RuntimeError(f"FFmpeg giải mã audio 44.1 kHz cho Apollo thất bại: {err}")
    n_samples = len(res.stdout) // (2 * 4)
    if n_samples == 0:
        raise RuntimeError("File âm thanh rỗng, không thể xử lý Apollo.")
    pcm = np.frombuffer(res.stdout[: n_samples * 8], dtype="<f4").reshape(n_samples, 2).copy()
    return pcm


def _stft_chunk(pcm_2ch: Any) -> Any:
    """Compute centered STFT matching torch.stft(n_fft=882, hop=441, hann_window)."""
    padded = np.pad(pcm_2ch, ((_HOP, _HOP), (0, 0)), mode="reflect")
    frames_view = np.lib.stride_tricks.sliding_window_view(padded, _NFFT, axis=0)[::_HOP]
    # frames_view: (T, 2, 882) -> (2, T, 882)
    win_frames = np.transpose(frames_view, (1, 0, 2)) * _HANN_WIN[None, None, :]
    spec_c = np.fft.rfft(win_frames, axis=-1)  # (2, T, 442)
    spec_c = np.transpose(spec_c, (0, 2, 1))   # (2, 442, T)
    return np.stack([spec_c.real.astype(np.float32), spec_c.imag.astype(np.float32)], axis=-1)


def _istft_chunk(spec: Any, target_len: int) -> Any:
    """Inverse centered STFT matching torch.istft(n_fft=882, hop=441, hann_window)."""
    c = spec[..., 0].astype(np.float32) + 1j * spec[..., 1].astype(np.float32)  # (2, 442, T)
    frames_td = np.fft.irfft(c, n=_NFFT, axis=1).astype(np.float32)             # (2, 882, T)
    frames_td *= _HANN_WIN[None, :, None]
    n_frames = frames_td.shape[2]
    total_len = (n_frames - 1) * _HOP + _NFFT
    out = np.zeros((2, total_len), dtype=np.float32)
    norm = np.zeros((total_len,), dtype=np.float32)
    win_sq = _HANN_WIN * _HANN_WIN
    for t in range(n_frames):
        s = t * _HOP
        out[:, s : s + _NFFT] += frames_td[:, :, t]
        norm[s : s + _NFFT] += win_sq
    valid = norm > 1e-8
    out[:, valid] /= norm[valid][None, :]
    sliced = out[:, _HOP : _HOP + target_len]
    return np.ascontiguousarray(sliced.T, dtype=np.float32)


class _StreamingWav24Writer:
    """Stream float32 [-1, 1] stereo/mono PCM to a 24-bit PCM WAV file."""

    def __init__(self, dest_wav: Path, sample_rate: int, channels: int, expected_frames: int) -> None:
        self.dest_wav = dest_wav
        self.sample_rate = sample_rate
        self.channels = channels
        self._use_direct = expected_frames * channels * 3 + 44 <= 0x7FFF0000
        self._fh: Any = None
        self._proc: Any = None
        self._data_bytes = 0

    def __enter__(self) -> _StreamingWav24Writer:
        self.dest_wav.parent.mkdir(parents=True, exist_ok=True)
        if self._use_direct:
            self._fh = open(self.dest_wav, "wb")
            byte_rate = self.sample_rate * self.channels * 3
            block_align = self.channels * 3
            hdr = struct.pack(
                "<4sI4s4sIHHIIHH4sI",
                b"RIFF", 36, b"WAVE", b"fmt ", 16,
                1, self.channels, self.sample_rate, byte_rate, block_align, 24,
                b"data", 0,
            )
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
        clipped = np.clip(arr, -1.0, 1.0)
        if self._use_direct:
            scaled = np.rint(clipped * 8388607.0).astype("<i4").reshape(-1)
            raw = scaled.view(np.uint8).reshape(-1, 4)[:, :3].tobytes()
            self._fh.write(raw)
            self._data_bytes += len(raw)
        else:
            raw = np.ascontiguousarray(clipped, dtype="<f4").tobytes()
            assert self._proc.stdin is not None
            self._proc.stdin.write(raw)

    def finalize(self, min_bytes: int = 1024) -> Path:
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
                raise RuntimeError("Ghi WAV Apollo thất bại hoặc tệp bị rỗng")
            return self.dest_wav
        assert self._proc is not None and self._proc.stdin is not None
        self._proc.stdin.close()
        err_bytes = self._proc.stderr.read() if self._proc.stderr is not None else b""
        self._proc.wait()
        err_msg = err_bytes.decode("utf-8", errors="replace").strip()
        if self._proc.returncode or not self.dest_wav.is_file() or self.dest_wav.stat().st_size < min_bytes:
            self.dest_wav.unlink(missing_ok=True)
            raise RuntimeError(err_msg or "FFmpeg ghi WAV Apollo thất bại hoặc tệp bị rỗng")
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


def run_apollo(
    source: Path,
    dest_wav: Path,
    channels: int = 2,
    cancel_event: threading.Event | None = None,
    progress_cb: Callable[[float, str], None] | None = None,
) -> Path:
    """Run Apollo Universal ONNX music restoration at 44.1 kHz with overlap-add."""
    if not is_available():
        raise RuntimeError(
            "Thiếu onnxruntime hoặc models/apollo.onnx để chạy Phục hồi Nhạc Nén AI (Apollo)."
        )
    ch = max(1, min(2, int(channels or 2)))
    pcm = _decode_44k_f32(source)
    total_in = len(pcm)

    sess = _get_apollo_session()
    in_name = sess.get_inputs()[0].name
    out_name = sess.get_outputs()[0].name
    cpu_sess: Any = None

    fade_in = np.linspace(0.0, 1.0, _OVERLAP, dtype=np.float32)[:, np.newaxis]
    fade_out = 1.0 - fade_in
    total_chunks = max(1, (max(0, total_in - _CHUNK) + _STEP - 1) // _STEP + 1)

    prev_tail: Any = None
    done_chunks = 0
    pos = 0
    t_start = time.perf_counter()

    with _StreamingWav24Writer(dest_wav, _SR, ch, total_in) as writer:
        while pos < total_in:
            if cancel_event and cancel_event.is_set():
                raise InterruptedError("Đã hủy")
            end = min(total_in, pos + _CHUNK)
            seg = pcm[pos:end]
            orig_len = len(seg)
            if orig_len < _CHUNK:
                seg_in = np.pad(seg, ((0, _CHUNK - orig_len), (0, 0)), mode="reflect")
            else:
                seg_in = seg

            spec_in = _stft_chunk(seg_in)

            def _infer(active_sess: Any) -> Any:
                spec_out = active_sess.run([out_name], {in_name: spec_in})[0]
                return _istft_chunk(spec_out, orig_len)

            if cpu_sess is None:
                try:
                    with _DML_LOCK:
                        pred_lr = _infer(sess)
                    seg_peak = float(np.max(np.abs(seg)))
                    ok = bool(np.all(np.isfinite(pred_lr))) and (
                        float(np.max(np.abs(pred_lr))) >= 1e-6 or seg_peak < 1e-4
                    )
                except Exception:
                    ok = False
                if not ok:
                    opts = ort.SessionOptions()
                    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
                    opts.intra_op_num_threads = _CPU_THREADS
                    opts.inter_op_num_threads = 1
                    cpu_sess = ort.InferenceSession(
                        str(APOLLO_MODEL_PATH), sess_options=opts, providers=["CPUExecutionProvider"]
                    )
                    pred_lr = _infer(cpu_sess)
            else:
                pred_lr = _infer(cpu_sess)

            is_last = end >= total_in
            if prev_tail is None:
                if is_last or len(pred_lr) <= _OVERLAP:
                    to_write = pred_lr
                else:
                    to_write = pred_lr[:-_OVERLAP]
                    prev_tail = pred_lr[-_OVERLAP:].copy()
            else:
                ov = min(_OVERLAP, len(pred_lr), len(prev_tail))
                blended = prev_tail[:ov] * fade_out[:ov] + pred_lr[:ov] * fade_in[:ov]
                rest = pred_lr[ov:]
                if is_last or len(rest) <= _OVERLAP:
                    to_write = np.concatenate([blended, rest], axis=0) if len(rest) else blended
                    prev_tail = None
                else:
                    to_write = np.concatenate([blended, rest[:-_OVERLAP]], axis=0)
                    prev_tail = rest[-_OVERLAP:].copy()

            if ch == 1:
                to_write = (0.5 * (to_write[:, 0:1] + to_write[:, 1:2])).astype(np.float32)
            writer.write(to_write)

            done_chunks += 1
            if progress_cb is not None:
                elapsed = max(0.01, time.perf_counter() - t_start)
                audio_done = min(total_in, end) / float(_SR)
                sp = f"{audio_done / elapsed:.2f}x"
                progress_cb(min(99.0, done_chunks * 100.0 / total_chunks), sp)

            if is_last:
                break
            pos += _STEP

        if prev_tail is not None and len(prev_tail):
            out_tail = (0.5 * (prev_tail[:, 0:1] + prev_tail[:, 1:2])).astype(np.float32) if ch == 1 else prev_tail
            writer.write(out_tail)

        return writer.finalize(min_bytes=max(1024, total_in // 10))
