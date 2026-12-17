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
from typing import Any, Callable

from ai_ort import create_ort_session, get_ort_providers, has_gpu_provider

try:
    import numpy as np
    import onnxruntime as ort
except ImportError:  # pragma: no cover - optional runtime
    np = None  # type: ignore[assignment]
    ort = None  # type: ignore[assignment]

STEM_MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / "Kim_Vocal_2.onnx"
VOC_FT_MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / "UVR-MDX-NET-Voc_FT.onnx"
DEREVERB_MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / "Reverb_HQ_By_FoxJoy.onnx"
DEMUCS_MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / "htdemucs_fp16weights.onnx"
ROFORMER_MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / "roformer" / "duality_student_core_t1100.onnx"
ROFORMER_DATA_PATH = ROFORMER_MODEL_PATH.with_name("duality_student_core_t1100.onnx.data")
_DEMUCS_SOURCES = ("drums", "bass", "other", "vocals")
_DEMUCS_SAMPLES = int(7.8 * 44100)  # 343,980 samples
_SUBPROCESS_FLAGS = getattr(subprocess, "CREATE_NO_WINDOW", 0) if os.name == "nt" else 0
_DML_LOCK = threading.Lock()
_CPU_THREADS = max(4, (os.cpu_count() or 4) - 2)
_ACTIVE_MDX_PATH: Path | None = None
_ACTIVE_MDX_SESS: Any = None
_CUDA_MDX_CACHE: dict[Path, Any] = {}

_HOP = 1024
_KIM_N_FFT = 7680
_KIM_DIM_F = 3072
_KIM_DIM_T = 256
_KIM_COMPENSATE = 1.009

_VOC_FT_N_FFT = 7680
_VOC_FT_DIM_F = 3072
_VOC_FT_DIM_T = 256
_VOC_FT_COMPENSATE = 1.021

_DEREVERB_N_FFT = 6144
_DEREVERB_DIM_F = 3072
_DEREVERB_DIM_T = 512
_DEREVERB_COMPENSATE = 1.035
_DEREVERB_IS_REVERB_STEM = True


def is_available() -> bool:
    """Return True if numpy, onnxruntime, and models/Kim_Vocal_2.onnx are present."""
    return np is not None and ort is not None and STEM_MODEL_PATH.is_file()


def is_voc_ft_available() -> bool:
    """Return True if numpy, onnxruntime, and models/UVR-MDX-NET-Voc_FT.onnx are present."""
    return np is not None and ort is not None and VOC_FT_MODEL_PATH.is_file()


def is_dereverb_available() -> bool:
    """Return True if numpy, onnxruntime, and models/Reverb_HQ_By_FoxJoy.onnx are present."""
    return np is not None and ort is not None and DEREVERB_MODEL_PATH.is_file()


def is_demucs_available() -> bool:
    """Return True if numpy, onnxruntime, and models/htdemucs_fp16weights.onnx are present."""
    return np is not None and ort is not None and DEMUCS_MODEL_PATH.is_file()


def is_roformer_available() -> bool:
    """Return True if numpy, onnxruntime, and models/roformer/duality_student_core_t1100.onnx(.data) exist."""
    return (
        np is not None
        and ort is not None
        and ROFORMER_MODEL_PATH.is_file()
        and ROFORMER_DATA_PATH.is_file()
    )


def _get_providers() -> list[str]:
    return get_ort_providers()


def _create_session(model_path: Path, opts: Any) -> Any:
    return create_ort_session(model_path, opts)


def _release_other_ai_sessions() -> None:
    """Release cached sessions from ai_df3 / ai_sr / ai_apollo / cover_sr / whisper to free VRAM/RAM."""
    for mod_name, fn_name in (
        ("ai_df3", "release_sessions"),
        ("ai_sr", "release_sessions"),
        ("ai_apollo", "clear_apollo_cache"),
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


def release_mdx_session(force: bool = False) -> None:
    """Release resident MDX sessions (unless AUDIO_CUDA_KEEP_MODELS=1 on CUDA and force=False)."""
    global _ACTIVE_MDX_PATH, _ACTIVE_MDX_SESS
    keep_cuda = (
        not force
        and os.environ.get("AUDIO_CUDA_KEEP_MODELS", "").strip().lower() in ("1", "true", "yes")
        and "CUDAExecutionProvider" in _get_providers()
    )
    with _DML_LOCK:
        if not keep_cuda:
            _CUDA_MDX_CACHE.clear()
        if _ACTIVE_MDX_SESS is not None and not keep_cuda:
            _ACTIVE_MDX_SESS = None
            _ACTIVE_MDX_PATH = None
            gc.collect()
        if not keep_cuda:
            _release_other_ai_sessions()


def _get_mdx_session(model_path: Path, missing_msg: str) -> Any:
    """Cache all MDX sessions on 80GB H100 CUDA when AUDIO_CUDA_KEEP_MODELS=1; single session otherwise."""
    global _ACTIVE_MDX_PATH, _ACTIVE_MDX_SESS
    if np is None or ort is None or not model_path.is_file():
        raise RuntimeError(missing_msg)
    keep_cuda = (
        os.environ.get("AUDIO_CUDA_KEEP_MODELS", "").strip().lower() in ("1", "true", "yes")
        and "CUDAExecutionProvider" in _get_providers()
    )
    with _DML_LOCK:
        if keep_cuda:
            cached = _CUDA_MDX_CACHE.get(model_path)
            if cached is not None:
                return cached
            opts = ort.SessionOptions()
            opts.intra_op_num_threads = _CPU_THREADS
            opts.inter_op_num_threads = 1
            try:
                sess = _create_session(model_path, opts)
            except Exception:
                _CUDA_MDX_CACHE.clear()
                _release_other_ai_sessions()
                sess = _create_session(model_path, opts)
            _CUDA_MDX_CACHE[model_path] = sess
            return sess
        if _ACTIVE_MDX_SESS is not None and _ACTIVE_MDX_PATH == model_path:
            return _ACTIVE_MDX_SESS
        if _ACTIVE_MDX_SESS is not None:
            _ACTIVE_MDX_SESS = None
            _ACTIVE_MDX_PATH = None
            gc.collect()
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = _CPU_THREADS
        opts.inter_op_num_threads = 1
        try:
            _ACTIVE_MDX_SESS = _create_session(model_path, opts)
        except Exception:
            _release_other_ai_sessions()
            _ACTIVE_MDX_SESS = _create_session(model_path, opts)
        _ACTIVE_MDX_PATH = model_path
        return _ACTIVE_MDX_SESS


def _get_session() -> Any:
    return _get_mdx_session(
        STEM_MODEL_PATH,
        "Thiếu onnxruntime hoặc models/Kim_Vocal_2.onnx để chạy tách AI Vocal + Beat.",
    )


def _get_voc_ft_session() -> Any:
    return _get_mdx_session(
        VOC_FT_MODEL_PATH,
        "Thiếu onnxruntime hoặc models/UVR-MDX-NET-Voc_FT.onnx để chạy tách AI Ensemble.",
    )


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
    dest_wav.parent.mkdir(parents=True, exist_ok=True)
    arr = np.ascontiguousarray(audio, dtype="<f4")
    nbytes = int(arr.nbytes)
    ch = int(arr.shape[1])
    if nbytes <= 3_500_000_000:
        sr = 44100
        hdr = struct.pack(
            "<4sI4s4sIHHIIHH4sI",
            b"RIFF", 36 + nbytes, b"WAVE", b"fmt ", 16, 3, ch, sr, sr * ch * 4, ch * 4, 32, b"data", nbytes
        )
        raw = memoryview(arr).cast("B")
        try:
            with open(dest_wav, "wb") as f:
                f.write(hdr)
                step = 16 * 1024 * 1024
                for off in range(0, nbytes, step):
                    f.write(raw[off : off + step])
        except Exception:
            dest_wav.unlink(missing_ok=True)
            raise
        if not dest_wav.is_file() or dest_wav.stat().st_size < 44 + nbytes:
            dest_wav.unlink(missing_ok=True)
            raise RuntimeError("Ghi WAV float32 stem thất bại")
        return dest_wav

    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise RuntimeError("Không tìm thấy FFmpeg trong PATH.")
    cmd = [
        ffmpeg, "-hide_banner", "-nostdin", "-y", "-v", "error",
        "-f", "f32le", "-ar", "44100", "-ac", "2", "-i", "pipe:0",
        "-c:a", "pcm_s24le", "-rf64", "auto", str(dest_wav),
    ]
    min_bytes = max(1024, len(arr) * 2 * 2)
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
        raise RuntimeError(err_msg or "FFmpeg ghi WAV stem thất bại hoặc tệp bị rỗng")
    return dest_wav


def _stft_stereo(wav_chunk: Any, win: Any, n_fft: int, dim_f: int, dim_t: int) -> Any:
    """Compute (1, 4, dim_f, dim_t) STFT tensor for a ((dim_t - 1)*hop, 2) stereo chunk."""
    pad_half = n_fft // 2
    padded = np.pad(wav_chunk, ((pad_half, pad_half), (0, 0)), mode="reflect" if len(wav_chunk) > pad_half else "constant")
    planes = []
    for ch in range(2):
        frames = np.lib.stride_tricks.sliding_window_view(padded[:, ch], n_fft)[::_HOP]
        frames = frames[:dim_t] * win
        spec = np.fft.rfft(frames, n=n_fft, axis=1)[:, :dim_f].T  # (dim_f, dim_t)
        planes.append(spec.real.astype(np.float32))
        planes.append(spec.imag.astype(np.float32))
    return np.stack(planes, axis=0)[np.newaxis, ...]


@lru_cache(maxsize=8)
def _mdx_ola_norm(n_fft: int, dim_t: int) -> Any:
    """Precomputed squared-Hann OLA normalization envelope for MDX iSTFT."""
    win = np.hanning(n_fft + 1)[:-1].astype(np.float32)
    win_sq = win * win
    total_padded = (dim_t - 1) * _HOP + n_fft
    norm = np.zeros(total_padded, dtype=np.float32)
    for i in range(dim_t):
        st = i * _HOP
        norm[st : st + n_fft] += win_sq
    return np.where(norm > 1e-8, norm, 1.0).astype(np.float32)


def _istft_stereo(
    spec_4ch: Any,
    win: Any,
    out_len: int,
    n_fft: int,
    dim_f: int,
    dim_t: int,
    batch_idx: int = 0,
) -> Any:
    """Reconstruct (out_len, 2) stereo PCM from (B, 4, dim_f, dim_t) tensor."""
    pad_half = n_fft // 2
    full_bins = n_fft // 2 + 1
    chunk_samples = (dim_t - 1) * _HOP
    total_padded = chunk_samples + n_fft
    norm = _mdx_ola_norm(n_fft, dim_t)
    out_lr = np.zeros((out_len, 2), dtype=np.float32)

    for ch in range(2):
        real = spec_4ch[batch_idx, ch * 2]
        imag = spec_4ch[batch_idx, ch * 2 + 1]
        full_spec = np.zeros((dim_t, full_bins), dtype=np.complex64)
        full_spec[:, :dim_f] = (real + 1j * imag).T
        time_frames = np.fft.irfft(full_spec, n=n_fft, axis=1).astype(np.float32) * win

        buf = np.zeros(total_padded, dtype=np.float32)
        if n_fft % _HOP == 0:
            step_f = n_fft // _HOP
            for p in range(step_f):
                grp = time_frames[p::step_f]
                if len(grp):
                    st = p * _HOP
                    buf[st : st + len(grp) * n_fft] += grp.ravel()
        else:
            for i in range(dim_t):
                st = i * _HOP
                buf[st : st + n_fft] += time_frames[i]
        buf /= norm
        out_lr[:, ch] = buf[pad_half : pad_half + out_len]
    return out_lr


def _run_mdx_chunks(
    sess: Any,
    mix: Any,
    n_fft: int,
    dim_f: int,
    dim_t: int,
    compensate: float,
    label: str,
    cancel_event: threading.Event | None = None,
    progress_cb: Callable[[float, str], None] | None = None,
) -> Any:
    total_samples = len(mix)
    chunk_samples = (dim_t - 1) * _HOP
    step_samples = (chunk_samples * 7) // 8
    overlap_samples = chunk_samples - step_samples

    in_name = sess.get_inputs()[0].name
    out_name = sess.get_outputs()[0].name
    win = np.hanning(n_fft + 1)[:-1].astype(np.float32)

    pred_out = np.zeros((total_samples, 2), dtype=np.float32)
    fade_in = (0.5 * (1.0 - np.cos(np.pi * np.linspace(0.0, 1.0, overlap_samples, dtype=np.float32))))[:, np.newaxis]
    fade_out = 1.0 - fade_in

    total_chunks = max(1, (max(0, total_samples - chunk_samples) + step_samples - 1) // step_samples + 1)
    pos = 0
    chunk_idx = 0
    provs = sess.get_providers() or []
    using_cuda = any(p in provs for p in ("TensorrtExecutionProvider", "CUDAExecutionProvider"))
    using_dml = "DmlExecutionProvider" in provs
    batch_size = 1 if using_dml else 2
    pending: list[tuple[int, int, int, Any]] = []

    def _run_single(spec_single: Any) -> Any:
        try:
            with _DML_LOCK:
                return sess.run([out_name], {in_name: spec_single})[0]
        except Exception:
            _release_other_ai_sessions()
            with _DML_LOCK:
                return sess.run([out_name], {in_name: spec_single})[0]

    def _prepare_stft(c_pos: int) -> tuple[int, int, int, Any]:
        c_end = min(total_samples, c_pos + chunk_samples)
        seg = mix[c_pos:c_end]
        c_len = len(seg)
        if c_len < chunk_samples:
            seg = np.pad(seg, ((0, chunk_samples - c_len), (0, 0)), mode="reflect" if c_len > 1 else "constant")
        return c_pos, c_end, c_len, _stft_stereo(seg, win, n_fft, dim_f, dim_t)

    def _accumulate(c_pos: int, c_end: int, c_len: int, pred: Any) -> None:
        nonlocal chunk_idx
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

    def _flush_batch() -> None:
        nonlocal batch_size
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
                pred = _istft_stereo(batch_out, win, c_len, n_fft, dim_f, dim_t, batch_idx=idx) * compensate
            else:
                spec_out = _run_single(spec_single)
                pred = _istft_stereo(spec_out, win, c_len, n_fft, dim_f, dim_t, batch_idx=0) * compensate
            _accumulate(c_pos, c_end, c_len, pred)
        pending.clear()

    if using_cuda and total_chunks > 1:
        if dim_t <= 256:
            cuda_bs = max(1, int(os.environ.get("AUDIO_CUDA_MDX_BATCH", "8")))
        else:
            cuda_bs = max(1, int(os.environ.get("AUDIO_CUDA_MDX_BATCH_512", "4")))
        effective_bs = cuda_bs
        starts = list(range(0, max(1, total_samples - chunk_samples + 1), step_samples))
        if not starts or (starts[-1] + chunk_samples < total_samples):
            last_start = starts[-1] + step_samples if starts else 0
            if last_start < total_samples:
                starts.append(last_start)

        def _run_cuda_batch(specs: list[Any]) -> Any:
            nonlocal effective_bs
            if len(specs) == 1:
                with _DML_LOCK:
                    return sess.run([out_name], {in_name: specs[0]})[0]
            out_parts: list[Any] = []
            i = 0
            while i < len(specs):
                sub = specs[i : i + effective_bs]
                if len(sub) == 1:
                    with _DML_LOCK:
                        out_parts.append(sess.run([out_name], {in_name: sub[0]})[0])
                    i += 1
                    continue
                try:
                    batch_in = np.concatenate(sub, axis=0)
                    with _DML_LOCK:
                        out_parts.append(sess.run([out_name], {in_name: batch_in})[0])
                    i += len(sub)
                except Exception:
                    effective_bs = max(1, len(sub) // 2)
            return out_parts[0] if len(out_parts) == 1 else np.concatenate(out_parts, axis=0)

        batches = [starts[i : i + cuda_bs] for i in range(0, len(starts), cuda_bs)]

        def _prep_batch(b_starts: list[int], ex: ThreadPoolExecutor) -> list[tuple[int, int, int, Any]]:
            return list(ex.map(_prepare_stft, b_starts))

        def _istft_batch(
            batch_out: Any,
            meta_list: list[tuple[int, int, int, Any]],
            ex: ThreadPoolExecutor,
        ) -> list[tuple[int, int, int, Any]]:
            def _one(idx_item: tuple[int, tuple[int, int, int, Any]]) -> tuple[int, int, int, Any]:
                idx, (c_pos, c_end, c_len, _) = idx_item
                pred = _istft_stereo(batch_out, win, c_len, n_fft, dim_f, dim_t, batch_idx=idx) * compensate
                return c_pos, c_end, c_len, pred

            return list(ex.map(_one, enumerate(meta_list)))

        n_workers = max(2, min(8, os.cpu_count() or 4))
        with ThreadPoolExecutor(max_workers=n_workers) as stft_ex, ThreadPoolExecutor(max_workers=n_workers) as post_ex:
            curr_meta = _prep_batch(batches[0], stft_ex)
            prev_post_fut: Any = None
            for b_idx, _ in enumerate(batches):
                if cancel_event and cancel_event.is_set():
                    raise InterruptedError("Đã hủy")
                next_meta_fut = (
                    stft_ex.submit(_prep_batch, batches[b_idx + 1], stft_ex)
                    if (b_idx + 1 < len(batches))
                    else None
                )
                batch_out = _run_cuda_batch([item[3] for item in curr_meta])
                if prev_post_fut is not None:
                    for c_pos, c_end, c_len, pred in prev_post_fut.result():
                        _accumulate(c_pos, c_end, c_len, pred)
                prev_post_fut = post_ex.submit(_istft_batch, batch_out, curr_meta, post_ex)
                if next_meta_fut is not None:
                    curr_meta = next_meta_fut.result()
            if prev_post_fut is not None:
                for c_pos, c_end, c_len, pred in prev_post_fut.result():
                    _accumulate(c_pos, c_end, c_len, pred)
        return pred_out

    if batch_size == 1 and total_chunks > 1:
        starts = list(range(0, max(1, total_samples - chunk_samples + 1), step_samples))
        if not starts or (starts[-1] + chunk_samples < total_samples):
            last_start = starts[-1] + step_samples if starts else 0
            if last_start < total_samples:
                starts.append(last_start)

        out_bufs = [
            np.empty((1, 4, dim_f, dim_t), dtype=np.float32),
            np.empty((1, 4, dim_f, dim_t), dtype=np.float32),
        ]
        io = sess.io_binding()
        use_iobind = True

        def _run_into_buf(spec_single: Any, buf: Any) -> Any:
            nonlocal use_iobind
            if use_iobind:
                try:
                    io.bind_cpu_input(in_name, spec_single)
                    io.bind_output(out_name, "cpu", 0, np.float32, buf.shape, buf.ctypes.data)
                    with _DML_LOCK:
                        sess.run_with_iobinding(io)
                    return buf
                except Exception:
                    use_iobind = False
            return _run_single(spec_single)

        def _post_chunk(spec_out: Any, c_pos: int, c_end: int, c_len: int) -> None:
            pred = _istft_stereo(spec_out, win, c_len, n_fft, dim_f, dim_t, batch_idx=0) * compensate
            _accumulate(c_pos, c_end, c_len, pred)

        slot_futs: list[Any] = [None, None]
        with ThreadPoolExecutor(max_workers=1) as stft_ex, ThreadPoolExecutor(max_workers=1) as post_ex:
            next_fut = stft_ex.submit(_prepare_stft, starts[0])
            for idx, _ in enumerate(starts):
                if cancel_event and cancel_event.is_set():
                    raise InterruptedError("Đã hủy")
                c_pos, c_end, c_len, spec_in = next_fut.result()
                if idx + 1 < len(starts):
                    next_fut = stft_ex.submit(_prepare_stft, starts[idx + 1])

                slot = idx & 1
                if slot_futs[slot] is not None:
                    slot_futs[slot].result()
                spec_out = _run_into_buf(spec_in, out_bufs[slot])
                slot_futs[slot] = post_ex.submit(_post_chunk, spec_out, c_pos, c_end, c_len)

            for fut in slot_futs:
                if fut is not None:
                    fut.result()
        return pred_out

    while pos < total_samples:
        if cancel_event and cancel_event.is_set():
            raise InterruptedError("Đã hủy")
        c_pos, end, seg_len, spec_in = _prepare_stft(pos)
        pending.append((c_pos, end, seg_len, spec_in))
        if len(pending) >= batch_size or end >= total_samples:
            _flush_batch()

        if end >= total_samples:
            break
        pos += step_samples

    return pred_out


def _run_mdx_with_shifts(
    sess: Any,
    mix: Any,
    n_fft: int,
    dim_f: int,
    dim_t: int,
    compensate: float,
    label: str,
    shifts: int = 1,
    cancel_event: threading.Event | None = None,
    progress_cb: Callable[[float, str], None] | None = None,
) -> Any:
    """Run MDX inference with optional time-shift equivariance (TTA) to eliminate chunk-edge artifacts."""
    n_shifts = max(1, int(shifts))
    if n_shifts == 1:
        return _run_mdx_chunks(
            sess, mix, n_fft, dim_f, dim_t, compensate, label, cancel_event, progress_cb
        )

    total_samples = len(mix)
    chunk_samples = (dim_t - 1) * _HOP
    acc = np.zeros_like(mix, dtype=np.float32)

    for k in range(n_shifts):
        if cancel_event and cancel_event.is_set():
            raise InterruptedError("Đã hủy")
        shift_amt = (k * chunk_samples) // n_shifts
        if shift_amt > 0:
            pad_mode = "reflect" if total_samples > shift_amt else "constant"
            shifted_mix = np.pad(mix, ((shift_amt, 0), (0, 0)), mode=pad_mode)
        else:
            shifted_mix = mix

        use_tta = (k % 2 == 1) and shifted_mix.ndim == 2 and shifted_mix.shape[1] == 2
        if use_tta:
            # MSST Test-Time Augmentation: stereo L/R flip + polarity inversion
            shifted_mix = -shifted_mix[:, ::-1]

        def _sub_prog(pct: float, sp: str, pass_idx: int = k) -> None:
            if progress_cb:
                overall = ((pass_idx + pct / 100.0) / n_shifts) * 100.0
                progress_cb(min(99.9, overall), f"{sp}({pass_idx + 1}/{n_shifts})")

        pred_shifted = _run_mdx_chunks(
            sess, shifted_mix, n_fft, dim_f, dim_t, compensate, label, cancel_event, _sub_prog
        )
        chunk_crop = pred_shifted[shift_amt : shift_amt + total_samples]
        acc += (-chunk_crop[:, ::-1]) if use_tta else chunk_crop

    return acc / float(n_shifts)


def separate_stems(
    source: Path,
    vocal_wav: Path,
    inst_wav: Path,
    shifts: int = 1,
    cancel_event: threading.Event | None = None,
    progress_cb: Callable[[float, str], None] | None = None,
) -> tuple[Path, Path]:
    """Separate source audio into 44.1 kHz stereo vocal and instrumental WAV files."""
    if not is_available():
        raise RuntimeError(
            "Thiếu onnxruntime hoặc models/Kim_Vocal_2.onnx để tách Vocal/Beat."
        )
    mix = _decode_44k_stereo(source)
    pred = _run_mdx_with_shifts(
        _get_session(),
        mix,
        _KIM_N_FFT,
        _KIM_DIM_F,
        _KIM_DIM_T,
        _KIM_COMPENSATE,
        "StemAI",
        shifts=shifts,
        cancel_event=cancel_event,
        progress_cb=progress_cb,
    )
    vocal_out = np.clip(pred, -1.0, 1.0)
    inst_out = np.clip(mix - vocal_out, -1.0, 1.0)
    with ThreadPoolExecutor(max_workers=2) as io_ex:
        fv = io_ex.submit(_encode_44k_wav, vocal_out, vocal_wav)
        fi = io_ex.submit(_encode_44k_wav, inst_out, inst_wav)
        return fv.result(), fi.result()


def separate_stems_ensemble(
    source: Path,
    vocal_wav: Path,
    inst_wav: Path,
    shifts: int = 1,
    cancel_event: threading.Event | None = None,
    progress_cb: Callable[[float, str], None] | None = None,
) -> tuple[Path, Path]:
    """Separate vocals/instrumental using dual-model ensemble (Kim_Vocal_2 + UVR-MDX-NET-Voc_FT)."""
    if not is_available():
        raise RuntimeError(
            "Thiếu onnxruntime hoặc models/Kim_Vocal_2.onnx để tách Vocal/Beat."
        )
    mix = _decode_44k_stereo(source)
    has_voc_ft = is_voc_ft_available()

    def _on_kim(pct: float, sp: str) -> None:
        if progress_cb:
            progress_cb(pct * (0.50 if has_voc_ft else 1.0), sp)

    pred_kim = _run_mdx_with_shifts(
        _get_session(),
        mix,
        _KIM_N_FFT,
        _KIM_DIM_F,
        _KIM_DIM_T,
        _KIM_COMPENSATE,
        "KimVocal2",
        shifts=shifts,
        cancel_event=cancel_event,
        progress_cb=_on_kim,
    )

    if has_voc_ft:
        def _on_vocft(pct: float, sp: str) -> None:
            if progress_cb:
                progress_cb(50.0 + pct * 0.50, sp)

        pred_vocft = _run_mdx_with_shifts(
            _get_voc_ft_session(),
            mix,
            _VOC_FT_N_FFT,
            _VOC_FT_DIM_F,
            _VOC_FT_DIM_T,
            _VOC_FT_COMPENSATE,
            "VocFT",
            shifts=shifts,
            cancel_event=cancel_event,
            progress_cb=_on_vocft,
        )
        vocal_out = np.clip(0.45 * pred_kim + 0.55 * pred_vocft, -1.0, 1.0)
    else:
        vocal_out = np.clip(pred_kim, -1.0, 1.0)

    inst_out = np.clip(mix - vocal_out, -1.0, 1.0)
    with ThreadPoolExecutor(max_workers=2) as io_ex:
        fv = io_ex.submit(_encode_44k_wav, vocal_out, vocal_wav)
        fi = io_ex.submit(_encode_44k_wav, inst_out, inst_wav)
        return fv.result(), fi.result()


def _get_dereverb_session() -> Any:
    return _get_mdx_session(
        DEREVERB_MODEL_PATH,
        "Thiếu onnxruntime hoặc models/Reverb_HQ_By_FoxJoy.onnx để khử vang AI.",
    )


def run_dereverb(
    source: Path,
    dest_wav: Path,
    shifts: int = 1,
    wet_mix: float = 0.0,
    cancel_event: threading.Event | None = None,
    progress_cb: Callable[[float, str], None] | None = None,
) -> Path:
    """Remove room reverb/echo using Reverb_HQ_By_FoxJoy ONNX (n_fft=6144) and write 44.1 kHz stereo WAV."""
    if not is_dereverb_available():
        raise RuntimeError(
            "Thiếu onnxruntime hoặc models/Reverb_HQ_By_FoxJoy.onnx để khử vang AI."
        )
    mix = _decode_44k_stereo(source)
    pred = _run_mdx_with_shifts(
        _get_dereverb_session(),
        mix,
        _DEREVERB_N_FFT,
        _DEREVERB_DIM_F,
        _DEREVERB_DIM_T,
        _DEREVERB_COMPENSATE,
        "DeReverb",
        shifts=shifts,
        cancel_event=cancel_event,
        progress_cb=progress_cb,
    )
    dry_raw = (mix - pred) if _DEREVERB_IS_REVERB_STEM else pred
    w = min(1.0, max(0.0, float(wet_mix)))
    if w > 0.0:
        dry_raw = dry_raw * (1.0 - w) + mix * w
    dry_out = np.clip(dry_raw, -1.0, 1.0)
    return _encode_44k_wav(dry_out, dest_wav)


@lru_cache(maxsize=1)
def _get_demucs_session() -> Any:
    if not is_demucs_available():
        raise RuntimeError(
            "Thiếu onnxruntime hoặc models/htdemucs_fp16weights.onnx để chạy tách 4 lớp Demucs v4."
        )
    opts = ort.SessionOptions()
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    opts.intra_op_num_threads = _CPU_THREADS
    opts.inter_op_num_threads = 1
    return ort.InferenceSession(
        str(DEMUCS_MODEL_PATH),
        sess_options=opts,
        providers=["CPUExecutionProvider"],
    )


def _make_demucs_window(n: int, overlap: int) -> Any:
    w = np.ones(n, dtype=np.float32)
    fade = (0.5 * (1.0 - np.cos(np.pi * np.linspace(0.0, 1.0, overlap, dtype=np.float32)))).astype(np.float32)
    w[:overlap] = fade
    w[-overlap:] = fade[::-1]
    return w


def separate_stems_demucs(
    source: Path,
    out_dir: Path,
    shifts: int = 1,
    cancel_event: threading.Event | None = None,
    progress_cb: Callable[[float, str], None] | None = None,
) -> dict[str, Path]:
    """Separate source audio into 44.1 kHz stereo drums, bass, other, and vocals WAV files."""
    if not is_demucs_available():
        raise RuntimeError(
            "Thiếu onnxruntime hoặc models/htdemucs_fp16weights.onnx để chạy tách 4 lớp Demucs v4."
        )
    mix_lr = _decode_44k_stereo(source)
    mix_orig = mix_lr.T  # (2, samples)
    orig_total = mix_orig.shape[1]
    sess = _get_demucs_session()
    in_name = sess.get_inputs()[0].name
    out_name = sess.get_outputs()[0].name

    overlap = _DEMUCS_SAMPLES // 4
    stride = _DEMUCS_SAMPLES - overlap
    window = _make_demucs_window(_DEMUCS_SAMPLES, overlap)
    n_shifts = max(1, int(shifts))
    acc_out = np.zeros((len(_DEMUCS_SOURCES), 2, orig_total), dtype=np.float32)

    for k in range(n_shifts):
        if cancel_event and cancel_event.is_set():
            raise InterruptedError("Đã hủy")
        shift_amt = (k * _DEMUCS_SAMPLES) // n_shifts
        if shift_amt > 0:
            pad_mode = "reflect" if orig_total > shift_amt else "constant"
            mix = np.pad(mix_orig, ((0, 0), (shift_amt, 0)), mode=pad_mode)
        else:
            mix = mix_orig

        total = mix.shape[1]
        n_chunks = max(1, (total + stride - 1) // stride)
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
                overall = ((k + (i + 1) / n_chunks) / n_shifts) * 100.0
                lbl = "Demucs4" if n_shifts == 1 else f"Demucs4({k + 1}/{n_shifts})"
                progress_cb(min(99.9, overall), lbl)

        out /= np.maximum(weight, 1e-8)
        acc_out += out[:, :, shift_amt : shift_amt + orig_total]

    acc_out /= float(n_shifts)
    out_dir.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(max_workers=4) as io_ex:
        futs = {
            name: io_ex.submit(_encode_44k_wav, np.clip(acc_out[idx].T, -1.0, 1.0), out_dir / f"{name}.wav")
            for idx, name in enumerate(_DEMUCS_SOURCES)
        }
        return {name: fut.result() for name, fut in futs.items()}


_ROFORMER_N_FFT = 2048
_ROFORMER_HOP = 441
_ROFORMER_FRAMES = 1100
_ROFORMER_PAD = _ROFORMER_N_FFT // 2
_ROFORMER_CHUNK = (_ROFORMER_FRAMES - 1) * _ROFORMER_HOP  # 484,659 (~10.99s)
_ROFORMER_STEP = (_ROFORMER_CHUNK * 3) // 4


@lru_cache(maxsize=1)
def _get_roformer_session() -> Any:
    if not is_roformer_available():
        raise RuntimeError(
            "Thiếu onnxruntime hoặc models/roformer/duality_student_core_t1100.onnx để chạy tách Mel-Band RoFormer."
        )
    opts = ort.SessionOptions()
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    opts.intra_op_num_threads = _CPU_THREADS
    opts.inter_op_num_threads = 1
    return ort.InferenceSession(
        str(ROFORMER_MODEL_PATH),
        sess_options=opts,
        providers=["CPUExecutionProvider"],
    )


@lru_cache(maxsize=1)
def _roformer_ola_norm() -> Any:
    win = np.hanning(_ROFORMER_N_FFT + 1)[:-1].astype(np.float32)
    win_sq = win * win
    total_padded = (_ROFORMER_FRAMES - 1) * _ROFORMER_HOP + _ROFORMER_N_FFT
    norm = np.zeros(total_padded, dtype=np.float32)
    for i in range(_ROFORMER_FRAMES):
        st = i * _ROFORMER_HOP
        norm[st : st + _ROFORMER_N_FFT] += win_sq
    return np.where(norm > 1e-8, norm, 1.0).astype(np.float32)


def _roformer_pack_stft(seg: Any, win: Any) -> Any:
    """Pack (484659, 2) stereo audio into [1, 2050, 1100, 2] float32 stft_repr."""
    padded = np.pad(
        seg,
        ((_ROFORMER_PAD, _ROFORMER_PAD), (0, 0)),
        mode="reflect" if len(seg) > _ROFORMER_PAD else "constant",
    )
    stft_repr = np.empty((1, (_ROFORMER_N_FFT // 2 + 1) * 2, _ROFORMER_FRAMES, 2), dtype=np.float32)
    for ch in range(2):
        frames = np.lib.stride_tricks.sliding_window_view(padded[:, ch], _ROFORMER_N_FFT)[::_ROFORMER_HOP]
        frames = frames[:_ROFORMER_FRAMES] * win
        spec = np.fft.rfft(frames, n=_ROFORMER_N_FFT, axis=1).T  # (1025, 1100)
        stft_repr[0, ch::2, :, 0] = spec.real.astype(np.float32)
        stft_repr[0, ch::2, :, 1] = spec.imag.astype(np.float32)
    return stft_repr


@lru_cache(maxsize=1)
def _roformer_scatter_idx() -> Any:
    return (
        np.arange(_ROFORMER_FRAMES, dtype=np.int32)[:, None] * _ROFORMER_HOP
        + np.arange(_ROFORMER_N_FFT, dtype=np.int32)[None, :]
    ).reshape(-1)


def _roformer_apply_istft(stft_repr: Any, masks: Any, win: Any, out_len: int) -> Any:
    """Apply complex masks [1, 2050, 1100, 2] to stft_repr and invert to (out_len, 2)."""
    s_c = stft_repr[0, :, :, 0] + 1j * stft_repr[0, :, :, 1]
    m_c = masks[0, :, :, 0] + 1j * masks[0, :, :, 1]
    masked = (s_c * m_c).astype(np.complex64)
    total_padded = (_ROFORMER_FRAMES - 1) * _ROFORMER_HOP + _ROFORMER_N_FFT
    norm = _roformer_ola_norm()
    idx = _roformer_scatter_idx()
    out_lr = np.zeros((out_len, 2), dtype=np.float32)
    for ch in range(2):
        frames = np.fft.irfft(masked[ch::2, :].T, n=_ROFORMER_N_FFT, axis=1).astype(np.float32) * win
        buf = np.bincount(idx, weights=frames.reshape(-1), minlength=total_padded).astype(np.float32)
        buf /= norm
        out_lr[:, ch] = buf[_ROFORMER_PAD : _ROFORMER_PAD + out_len]
    return out_lr


def separate_stems_roformer(
    source: Path,
    vocal_wav: Path,
    inst_wav: Path,
    shifts: int = 1,
    cancel_event: threading.Event | None = None,
    progress_cb: Callable[[float, str], None] | None = None,
) -> tuple[Path, Path]:
    """Separate vocals/instrumental using Mel-Band RoFormer Student ONNX (44.1 kHz stereo)."""
    if not is_roformer_available():
        raise RuntimeError(
            "Thiếu onnxruntime hoặc models/roformer/duality_student_core_t1100.onnx để chạy Mel-Band RoFormer."
        )
    mix = _decode_44k_stereo(source)
    total_samples = len(mix)
    sess = _get_roformer_session()
    win = np.hanning(_ROFORMER_N_FFT + 1)[:-1].astype(np.float32)

    n_shifts = max(1, int(shifts))
    acc_out = np.zeros_like(mix, dtype=np.float32)
    overlap_samples = _ROFORMER_CHUNK - _ROFORMER_STEP
    fade_in = (0.5 * (1.0 - np.cos(np.pi * np.linspace(0.0, 1.0, overlap_samples, dtype=np.float32))))[:, np.newaxis]
    fade_out = 1.0 - fade_in

    for k in range(n_shifts):
        if cancel_event and cancel_event.is_set():
            raise InterruptedError("Đã hủy")
        shift_amt = (k * _ROFORMER_CHUNK) // n_shifts
        if shift_amt > 0:
            pad_mode = "reflect" if total_samples > shift_amt else "constant"
            shifted_mix = np.pad(mix, ((shift_amt, 0), (0, 0)), mode=pad_mode)
        else:
            shifted_mix = mix

        s_len = len(shifted_mix)
        pred_shifted = np.zeros((s_len, 2), dtype=np.float32)
        starts = list(range(0, max(1, s_len - _ROFORMER_CHUNK + 1), _ROFORMER_STEP))
        if not starts or (starts[-1] + _ROFORMER_CHUNK < s_len):
            last_st = starts[-1] + _ROFORMER_STEP if starts else 0
            if last_st < s_len:
                starts.append(last_st)
        total_chunks = len(starts)

        def _prep(c_pos: int) -> tuple[int, int, int, Any]:
            c_end = min(s_len, c_pos + _ROFORMER_CHUNK)
            seg = shifted_mix[c_pos:c_end]
            c_len = len(seg)
            if c_len < _ROFORMER_CHUNK:
                seg = np.pad(seg, ((0, _ROFORMER_CHUNK - c_len), (0, 0)))
            return c_pos, c_end, c_len, _roformer_pack_stft(seg, win)

        with ThreadPoolExecutor(max_workers=1) as prep_ex:
            next_fut = prep_ex.submit(_prep, starts[0])
            for idx, _ in enumerate(starts):
                if cancel_event and cancel_event.is_set():
                    raise InterruptedError("Đã hủy")
                c_pos, c_end, c_len, stft_repr = next_fut.result()
                if idx + 1 < total_chunks:
                    next_fut = prep_ex.submit(_prep, starts[idx + 1])
                masks = sess.run(["masks"], {"stft_repr": stft_repr})[0]
                pred = _roformer_apply_istft(stft_repr, masks, win, c_len)
                if c_pos == 0:
                    pred_shifted[c_pos:c_end] = pred
                else:
                    ov = min(overlap_samples, c_len)
                    pred_shifted[c_pos : c_pos + ov] = (
                        pred_shifted[c_pos : c_pos + ov] * fade_out[:ov] + pred[:ov] * fade_in[:ov]
                    )
                    if c_len > ov:
                        pred_shifted[c_pos + ov : c_end] = pred[ov:c_len]
                if progress_cb:
                    overall = ((k + (idx + 1) / total_chunks) / n_shifts) * 100.0
                    lbl = "RoFormer" if n_shifts == 1 else f"RoFormer({k + 1}/{n_shifts})"
                    progress_cb(min(99.9, overall), lbl)

        acc_out += pred_shifted[shift_amt : shift_amt + total_samples]

    vocal_out = np.clip(acc_out / float(n_shifts), -1.0, 1.0)
    inst_out = np.clip(mix - vocal_out, -1.0, 1.0)
    with ThreadPoolExecutor(max_workers=2) as io_ex:
        fv = io_ex.submit(_encode_44k_wav, vocal_out, vocal_wav)
        fi = io_ex.submit(_encode_44k_wav, inst_out, inst_wav)
        return fv.result(), fi.result()
