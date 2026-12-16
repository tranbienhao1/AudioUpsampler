from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
import gc
import os
from pathlib import Path
import shutil
import struct
import subprocess
import sys
import threading
import time
from typing import Any, Callable

from ai_ort import create_ort_session, get_ort_providers, run_with_iobinding_safe
from pcm_stream import StreamingPcmReader, probe_duration_sec

try:
    import numpy as np
    import onnxruntime as ort
except ImportError:  # pragma: no cover - optional runtime
    np = None  # type: ignore[assignment]
    ort = None  # type: ignore[assignment]

APOLLO_MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / "apollo.onnx"
_SUBPROCESS_FLAGS = getattr(subprocess, "CREATE_NO_WINDOW", 0) if os.name == "nt" else 0

_SR = 44100
_NFFT = 882
_HOP = 441
_CHUNK = 88200   # 2.0 s at 44.1 kHz (T=201 frames)
_HALF_CHUNK = _CHUNK // 2  # 1.0 s (T=101 frames) for DML OOM fallback
_OVERLAP = 8820  # 0.20 s (20 frames) raised-cosine overlap
_CTX_PAD = 8820  # 0.20 s context padding cropped before stitching (Apollo --chunk-pad-seconds)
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
    return get_ort_providers()


def _release_other_ai_sessions() -> None:
    """Release cached sessions from other AI modules before loading Apollo DML."""
    for mod_name, fn_name in (
        ("ai_stem", "release_mdx_session"),
        ("ai_sr", "release_sessions"),
        ("ai_df3", "release_sessions"),
        ("ai_cover_sr", "clear_cache"),
        ("ai_whisper", "clear_cache"),
    ):
        mod = sys.modules.get(mod_name)
        rel = getattr(mod, fn_name, None) if mod is not None else None
        if callable(rel):
            try:
                rel()
            except Exception:
                pass
    gc.collect()


@lru_cache(maxsize=1)
def _get_apollo_session() -> Any:
    if not is_available():
        raise RuntimeError(
            "Thiếu onnxruntime hoặc models/apollo.onnx để chạy Phục hồi Nhạc Nén AI (Apollo)."
        )
    _release_other_ai_sessions()
    opts = ort.SessionOptions()
    return create_ort_session(APOLLO_MODEL_PATH, opts)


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
    return np.frombuffer(res.stdout[: n_samples * 8], dtype="<f4").reshape(n_samples, 2).copy()


def _stft_chunk(pcm_2ch: Any) -> Any:
    """Compute centered STFT matching torch.stft(n_fft=882, hop=441, hann_window)."""
    padded = np.pad(pcm_2ch, ((_HOP, _HOP), (0, 0)), mode="reflect")
    frames_view = np.lib.stride_tricks.sliding_window_view(padded, _NFFT, axis=0)[::_HOP]
    win_frames = np.transpose(frames_view, (1, 0, 2)) * _HANN_WIN[None, None, :]
    spec_c = np.fft.rfft(win_frames, axis=-1)
    spec_c = np.transpose(spec_c, (0, 2, 1))
    return np.stack([spec_c.real.astype(np.float32), spec_c.imag.astype(np.float32)], axis=-1)


@lru_cache(maxsize=4)
def _apollo_ola_norm(n_frames: int) -> Any:
    """Precompute 2-phase vectorized OLA window normalization envelope."""
    total_len = (n_frames - 1) * _HOP + _NFFT
    norm = np.zeros(total_len, dtype=np.float32)
    win_sq = _HANN_WIN * _HANN_WIN
    n_even = (n_frames + 1) // 2
    n_odd = n_frames // 2
    if n_even:
        norm[: n_even * _NFFT] += np.tile(win_sq, n_even)
    if n_odd:
        norm[_HOP : _HOP + n_odd * _NFFT] += np.tile(win_sq, n_odd)
    return np.where(norm > 1e-8, norm, 1.0).astype(np.float32)


def _istft_chunk(spec: Any, target_len: int) -> Any:
    """Vectorized 2-phase inverse centered STFT matching torch.istft(n_fft=882, hop=441)."""
    c = spec[..., 0].astype(np.float32) + 1j * spec[..., 1].astype(np.float32)  # (2, 442, T)
    frames_td = np.fft.irfft(c, n=_NFFT, axis=1).astype(np.float32)             # (2, 882, T)
    frames_td = np.transpose(frames_td * _HANN_WIN[None, :, None], (0, 2, 1))  # (2, T, 882)
    n_frames = frames_td.shape[1]
    total_len = (n_frames - 1) * _HOP + _NFFT
    out = np.zeros((2, total_len), dtype=np.float32)
    even = frames_td[:, 0::2, :]
    odd = frames_td[:, 1::2, :]
    if even.shape[1]:
        out[:, : even.shape[1] * _NFFT] += np.ascontiguousarray(even).reshape(2, -1)
    if odd.shape[1]:
        out[:, _HOP : _HOP + odd.shape[1] * _NFFT] += np.ascontiguousarray(odd).reshape(2, -1)
    out /= _apollo_ola_norm(n_frames)[None, :]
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


def _infer_apollo_half_split(
    active_sess: Any,
    in_name: str,
    out_name: str,
    seg_in: Any,
    orig_len: int,
) -> Any:
    """Split a full 2.0s chunk into two 1.0s half-chunks on DirectML to recover from VRAM OOM."""
    half_ov = _OVERLAP // 2  # 4410 samples (0.10s)
    fade_in = (0.5 * (1.0 - np.cos(np.pi * np.linspace(0.0, 1.0, half_ov, dtype=np.float32))))[:, np.newaxis]
    fade_out = 1.0 - fade_in

    h1_in = seg_in[:_HALF_CHUNK]
    h2_start = _HALF_CHUNK - half_ov
    h2_in = np.pad(seg_in[h2_start:], ((0, max(0, _HALF_CHUNK - len(seg_in[h2_start:]))), (0, 0)), mode="reflect")
    h2_in = h2_in[:_HALF_CHUNK]

    s1 = _stft_chunk(h1_in)
    p1 = _istft_chunk(run_with_iobinding_safe(active_sess, {in_name: s1}, [out_name])[0], _HALF_CHUNK)
    s2 = _stft_chunk(h2_in)
    p2 = _istft_chunk(run_with_iobinding_safe(active_sess, {in_name: s2}, [out_name])[0], len(seg_in) - h2_start)

    out = np.empty((len(seg_in), 2), dtype=np.float32)
    out[:h2_start] = p1[:h2_start]
    out[h2_start : h2_start + half_ov] = p1[h2_start:] * fade_out + p2[:half_ov] * fade_in
    out[h2_start + half_ov :] = p2[half_ov:]
    return out[:orig_len]


def _apply_neural_headroom(pcm: Any, ceiling: float = 0.8414) -> tuple[Any, float]:
    """Scale peak down to -1.5 dBFS before Apollo inference and return inverse restore factor."""
    if not len(pcm):
        return pcm, 1.0
    peak = float(np.max(np.abs(pcm)))
    if peak > ceiling:
        return (pcm * np.float32(ceiling / peak)).astype(np.float32, copy=False), peak / ceiling
    return pcm, 1.0


def run_apollo(
    source: Path,
    dest_wav: Path,
    channels: int = 2,
    shifts: int = 1,
    cancel_event: threading.Event | None = None,
    progress_cb: Callable[[float, str], None] | None = None,
) -> Path:
    """Run Apollo Universal ONNX music restoration at 44.1 kHz with raised-cosine OLA & shifts."""
    if not is_available():
        raise RuntimeError(
            "Thiếu onnxruntime hoặc models/apollo.onnx để chạy Phục hồi Nhạc Nén AI (Apollo)."
        )
    ch = max(1, min(2, int(channels or 2)))
    n_shifts = max(1, int(shifts or 1))
    dur_sec = probe_duration_sec(source)
    if n_shifts >= 2 and dur_sec > 900.0:
        n_shifts = 1

    sess = _get_apollo_session()
    in_name = sess.get_inputs()[0].name
    out_name = sess.get_outputs()[0].name
    cpu_sess: Any = None
    force_half_dml = False

    fade_in = (0.5 * (1.0 - np.cos(np.pi * np.linspace(0.0, 1.0, _OVERLAP, dtype=np.float32))))[:, np.newaxis]
    fade_out = 1.0 - fade_in
    t_start = time.perf_counter()

    def _infer_apollo_chunk(seg_in: Any, seg_ctx: Any, pad_l: int, orig_len: int, seg_peak: float) -> Any:
        nonlocal cpu_sess, force_half_dml
        spec_in = _stft_chunk(seg_ctx)

        def _valid_pred(arr: Any) -> bool:
            return bool(np.all(np.isfinite(arr))) and (
                float(np.max(np.abs(arr))) >= 1e-6 or seg_peak < 1e-4
            )

        pred_lr: Any = None
        if cpu_sess is None:
            if not force_half_dml:
                try:
                    spec_out = run_with_iobinding_safe(sess, {in_name: spec_in}, [out_name], lock=_DML_LOCK)[0]
                    full_ctx = _istft_chunk(spec_out, pad_l + orig_len)
                    pred_lr = full_ctx[pad_l : pad_l + orig_len]
                    if not _valid_pred(pred_lr):
                        pred_lr = None
                except Exception:
                    pred_lr = None
            if pred_lr is None:
                try:
                    with _DML_LOCK:
                        pred_lr = _infer_apollo_half_split(sess, in_name, out_name, seg_in, orig_len)
                    if _valid_pred(pred_lr):
                        force_half_dml = True
                    else:
                        pred_lr = None
                except Exception:
                    pred_lr = None
            if pred_lr is None:
                opts = ort.SessionOptions()
                opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
                opts.intra_op_num_threads = _CPU_THREADS
                opts.inter_op_num_threads = 1
                cpu_sess = ort.InferenceSession(
                    str(APOLLO_MODEL_PATH), sess_options=opts, providers=["CPUExecutionProvider"]
                )
                spec_out = run_with_iobinding_safe(cpu_sess, {in_name: spec_in}, [out_name], lock=None)[0]
                full_ctx = _istft_chunk(spec_out, pad_l + orig_len)
                pred_lr = full_ctx[pad_l : pad_l + orig_len]
        else:
            spec_out = run_with_iobinding_safe(cpu_sess, {in_name: spec_in}, [out_name], lock=None)[0]
            full_ctx = _istft_chunk(spec_out, pad_l + orig_len)
            pred_lr = full_ctx[pad_l : pad_l + orig_len]
        return pred_lr

    if n_shifts == 1:
        est_total = max(_CHUNK, int(round(dur_sec * _SR))) if dur_sec > 0 else _CHUNK * 4
        total_chunks_est = max(1, (max(0, est_total - _CHUNK) + _STEP - 1) // _STEP + 1)
        scale = np.float32(0.8414)
        inv_scale = np.float32(1.0 / 0.8414)
        total_frames_actual = 0

        with (
            StreamingPcmReader(source, sample_rate=_SR, channels=2) as reader,
            _StreamingWav24Writer(dest_wav, _SR, ch, est_total) as writer,
        ):
            prev_tail: Any = None
            prev_left_ctx = np.zeros((0, 2), dtype=np.float32)

            def _emit_chunk(seg: Any, right_ctx: Any, is_last: bool, idx: int) -> None:
                nonlocal prev_tail, prev_left_ctx
                orig_len = len(seg)
                seg_in = np.pad(seg, ((0, _CHUNK - orig_len), (0, 0)), mode="reflect") if orig_len < _CHUNK else seg
                pad_l = len(prev_left_ctx)
                parts = [p for p in (prev_left_ctx, seg, right_ctx) if len(p)]
                seg_ctx = np.concatenate(parts, axis=0) if len(parts) > 1 else parts[0]
                if len(seg_ctx) < _CHUNK:
                    seg_ctx = np.pad(seg_ctx, ((0, _CHUNK - len(seg_ctx)), (0, 0)), mode="reflect")
                pred_lr = _infer_apollo_chunk(seg_in, seg_ctx, pad_l, orig_len, float(np.max(np.abs(seg))))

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

                out = (0.5 * (to_write[:, 0:1] + to_write[:, 1:2])).astype(np.float32) if ch == 1 else to_write
                writer.write((out * inv_scale).astype(np.float32, copy=False))
                if len(seg) > _OVERLAP:
                    non_ov = seg[:-_OVERLAP]
                    prev_left_ctx = non_ov[-_CTX_PAD:].copy()
                if progress_cb is not None:
                    elapsed = max(0.01, time.perf_counter() - t_start)
                    frac = min(0.99, (idx + 1) / max(idx + 1, total_chunks_est))
                    audio_done = frac * (est_total / float(_SR))
                    progress_cb(min(99.0, frac * 100.0), f"{audio_done / elapsed:.2f}x")

            pending_seg: Any = None
            pending_last = False
            chunk_idx = 0
            for _start_pos, seg_raw, is_last in reader.iter_chunks(_CHUNK, _OVERLAP, cancel_event=cancel_event):
                seg_cur = (seg_raw * scale).astype(np.float32, copy=False)
                total_frames_actual = reader.total_frames_read
                if pending_seg is not None:
                    # Extract non-overlapping right context from next chunk
                    r_ctx = seg_cur[_OVERLAP : _OVERLAP + _CTX_PAD]
                    _emit_chunk(pending_seg, r_ctx, False, chunk_idx)
                    chunk_idx += 1
                pending_seg = seg_cur
                pending_last = is_last
                if is_last:
                    break

            if pending_seg is not None:
                _emit_chunk(pending_seg, np.zeros((0, 2), dtype=np.float32), pending_last or True, chunk_idx)
            if prev_tail is not None and len(prev_tail):
                out = (0.5 * (prev_tail[:, 0:1] + prev_tail[:, 1:2])).astype(np.float32) if ch == 1 else prev_tail
                writer.write((out * inv_scale).astype(np.float32, copy=False))
            return writer.finalize(min_bytes=max(1024, total_frames_actual // 10))

    pcm_orig = _decode_44k_f32(source)
    pcm_orig, inv_scale = _apply_neural_headroom(pcm_orig)
    orig_total = len(pcm_orig)

    def _run_pass(pcm_in: Any, pass_idx: int, write_cb: Callable[[Any], None]) -> None:
        total_in = len(pcm_in)
        starts = list(range(0, max(1, total_in - _CHUNK + 1), _STEP))
        if not starts or (starts[-1] + _CHUNK < total_in):
            last_st = starts[-1] + _STEP if starts else 0
            if last_st < total_in:
                starts.append(last_st)
        total_chunks = len(starts)

        def _prep(c_pos: int) -> tuple[int, Any, Any, int, int, Any]:
            c_end = min(total_in, c_pos + _CHUNK)
            seg = pcm_in[c_pos:c_end]
            orig_len = len(seg)
            seg_in = np.pad(seg, ((0, _CHUNK - orig_len), (0, 0)), mode="reflect") if orig_len < _CHUNK else seg
            ctx_l = max(0, c_pos - _CTX_PAD)
            pad_l = c_pos - ctx_l
            ctx_r = min(total_in, c_end + _CTX_PAD)
            seg_ctx = pcm_in[ctx_l:ctx_r]
            if len(seg_ctx) < _CHUNK:
                seg_ctx = np.pad(seg_ctx, ((0, _CHUNK - len(seg_ctx)), (0, 0)), mode="reflect")
            return c_end, seg, seg_in, orig_len, pad_l, seg_ctx

        prev_tail: Any = None
        with ThreadPoolExecutor(max_workers=1) as prep_ex:
            next_fut = prep_ex.submit(_prep, starts[0])
            for idx, _ in enumerate(starts):
                if cancel_event and cancel_event.is_set():
                    raise InterruptedError("Đã hủy")
                c_end, seg, seg_in, orig_len, pad_l, seg_ctx = next_fut.result()
                if idx + 1 < total_chunks:
                    next_fut = prep_ex.submit(_prep, starts[idx + 1])

                pred_lr = _infer_apollo_chunk(seg_in, seg_ctx, pad_l, orig_len, float(np.max(np.abs(seg))))

                is_last = c_end >= total_in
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

                write_cb(to_write)
                if progress_cb is not None:
                    elapsed = max(0.01, time.perf_counter() - t_start)
                    frac = (pass_idx + (idx + 1) / total_chunks) / n_shifts
                    audio_done = frac * (orig_total / float(_SR))
                    sp = f"{audio_done / elapsed:.2f}x"
                    progress_cb(min(99.0, frac * 100.0), sp)

        if prev_tail is not None and len(prev_tail):
            write_cb(prev_tail)

    with _StreamingWav24Writer(dest_wav, _SR, ch, orig_total) as writer:
        acc = np.zeros((orig_total, 2), dtype=np.float32)
        for k in range(n_shifts):
            if cancel_event and cancel_event.is_set():
                raise InterruptedError("Đã hủy")
            shift_amt = (k * _CHUNK) // n_shifts
            if shift_amt > 0:
                pad_mode = "reflect" if orig_total > shift_amt else "constant"
                shifted = np.pad(pcm_orig, ((shift_amt, 0), (0, 0)), mode=pad_mode)
            else:
                shifted = pcm_orig
            chunks_buf: list[Any] = []
            _run_pass(shifted, k, chunks_buf.append)
            full_pass = np.concatenate(chunks_buf, axis=0)
            acc += full_pass[shift_amt : shift_amt + orig_total]
        acc /= float(n_shifts)
        if inv_scale != 1.0:
            acc *= np.float32(inv_scale)
        out_final = (0.5 * (acc[:, 0:1] + acc[:, 1:2])).astype(np.float32) if ch == 1 else acc
        writer.write(out_final)
        return writer.finalize(min_bytes=max(1024, orig_total // 10))
