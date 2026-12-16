from __future__ import annotations

import math
import os
import shutil
import struct
import subprocess
import threading
from functools import lru_cache
import gc
from pathlib import Path
from typing import Any, Callable

from ai_ort import create_ort_session

try:
    import numpy as np
except ImportError:
    np = None  # type: ignore[assignment]

try:
    import onnxruntime as ort
except ImportError:
    ort = None  # type: ignore[assignment]

DF3_DIR = Path(__file__).resolve().parent.parent / "models" / "df3"
ENC_PATH = DF3_DIR / "enc.onnx"
ERB_DEC_PATH = DF3_DIR / "erb_dec.onnx"
DF_DEC_PATH = DF3_DIR / "df_dec.onnx"

SR = 48000
FFT_SIZE = 960
HOP_SIZE = 480
FREQ_BINS = FFT_SIZE // 2 + 1  # 481
NB_ERB = 32
NB_DF = 96
DF_ORDER = 5
DF_LOOKAHEAD = 2
CONV_LOOKAHEAD = 2
NORM_TAU = 1.0
ALPHA = math.exp(-HOP_SIZE / (SR * NORM_TAU))
MIN_NB_ERB_FREQS = 2

_SUBPROCESS_FLAGS = getattr(subprocess, "CREATE_NO_WINDOW", 0) if os.name == "nt" else 0
_DML_LOCK = threading.Lock()
_CPU_THREADS = max(4, (os.cpu_count() or 4) - 2)


def is_available() -> bool:
    return (
        np is not None
        and ort is not None
        and ENC_PATH.is_file()
        and ERB_DEC_PATH.is_file()
        and DF_DEC_PATH.is_file()
    )


def _create_session(model_path: Path, opts: Any) -> Any:
    return create_ort_session(model_path, opts)


@lru_cache(maxsize=1)
def _get_sessions() -> tuple[Any, Any, Any]:
    if not is_available():
        raise RuntimeError(
            "Thiếu onnxruntime hoặc models/df3/{enc,erb_dec,df_dec}.onnx để chạy DeepFilterNet3."
        )
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = _CPU_THREADS
    opts.inter_op_num_threads = 1
    return (
        _create_session(ENC_PATH, opts),
        _create_session(ERB_DEC_PATH, opts),
        _create_session(DF_DEC_PATH, opts),
    )


def release_sessions() -> None:
    """Release cached DFNet3 DirectML sessions to free VRAM for other AI models."""
    with _DML_LOCK:
        _get_sessions.cache_clear()
        gc.collect()


@lru_cache(maxsize=1)
def _vorbis_window() -> Any:
    half = FFT_SIZE / 2.0
    s = np.sin(0.5 * np.pi * (np.arange(FFT_SIZE, dtype=np.float64) + 0.5) / half)
    return np.sin(0.5 * np.pi * s * s).astype(np.float32)


@lru_cache(maxsize=1)
def _erb_filterbanks() -> tuple[Any, Any]:
    """Build forward (481, 32) and inverse (32, 481) ERB filterbanks matching libDF."""
    def freq2erb(f: float) -> float:
        return 9.265 * math.log1p(f / (24.7 * 9.265))

    def erb2freq(e: float) -> float:
        return 24.7 * 9.265 * (math.exp(e / 9.265) - 1.0)

    nyq = SR / 2.0
    df = SR / float(FFT_SIZE)
    erb_lo = freq2erb(0.0)
    erb_hi = freq2erb(nyq)
    step = (erb_hi - erb_lo) / NB_ERB

    widths: list[int] = []
    prev_freq = 0
    freq_over = 0
    for i in range(1, NB_ERB + 1):
        f = erb2freq(erb_lo + i * step)
        fb = int(round(f / df))
        nb_freqs = fb - prev_freq - freq_over
        if nb_freqs < MIN_NB_ERB_FREQS:
            freq_over = MIN_NB_ERB_FREQS - nb_freqs
            nb_freqs = MIN_NB_ERB_FREQS
        else:
            freq_over = 0
        widths.append(nb_freqs)
        prev_freq = fb

    widths[-1] += 1
    diff = FREQ_BINS - sum(widths)
    if diff != 0:
        widths[-1] += diff

    fb_fwd = np.zeros((FREQ_BINS, NB_ERB), dtype=np.float32)
    fb_inv = np.zeros((NB_ERB, FREQ_BINS), dtype=np.float32)
    idx = 0
    for band_i, w in enumerate(widths):
        fb_fwd[idx : idx + w, band_i] = 1.0 / max(1, w)
        fb_inv[band_i, idx : idx + w] = 1.0
        idx += w
    return fb_fwd, fb_inv


def _stft(mono_48k: Any) -> tuple[Any, int]:
    """Vorbis-windowed 960-pt STFT with 480-pt hop. Returns (spec (T, 481) complex64, orig_len)."""
    orig_len = len(mono_48k)
    win = _vorbis_window()
    pad_left = FFT_SIZE - HOP_SIZE  # 480
    padded = np.pad(mono_48k.astype(np.float32, copy=False), (pad_left, FFT_SIZE))
    n_frames = (len(padded) - FFT_SIZE) // HOP_SIZE + 1
    strides = (padded.strides[0] * HOP_SIZE, padded.strides[0])
    frames = np.lib.stride_tricks.as_strided(
        padded, shape=(n_frames, FFT_SIZE), strides=strides
    ).copy()
    frames *= win
    # Normalize by FFT_SIZE to match libDF wnorm scaling
    spec = (np.fft.rfft(frames, n=FFT_SIZE, axis=1) / float(FFT_SIZE)).astype(np.complex64)
    return spec, orig_len


def _istft(spec: Any, orig_len: int) -> Any:
    """Vectorized 2-phase inverse Vorbis-windowed STFT reconstructing 48 kHz mono float32."""
    win = _vorbis_window()
    pad_left = FFT_SIZE - HOP_SIZE
    n_frames = spec.shape[0]
    total_len = (n_frames - 1) * HOP_SIZE + FFT_SIZE
    time_frames = np.fft.irfft(spec, n=FFT_SIZE, axis=1).real.astype(np.float32) * float(FFT_SIZE)
    time_frames *= win

    out = np.zeros(total_len, dtype=np.float32)
    even = time_frames[0::2]
    odd = time_frames[1::2]
    if len(even):
        out[: len(even) * FFT_SIZE] += np.ascontiguousarray(even).reshape(-1)
    if len(odd):
        out[HOP_SIZE : HOP_SIZE + len(odd) * FFT_SIZE] += np.ascontiguousarray(odd).reshape(-1)
    trimmed = out[pad_left : pad_left + orig_len]
    return np.clip(trimmed, -1.0, 1.0)


def _extract_features(spec: Any) -> tuple[Any, Any]:
    """Extract normalized feat_erb (1,1,T,32) and feat_spec (1,2,T,96) with lookahead shift."""
    t_steps = spec.shape[0]
    fb_fwd, _ = _erb_filterbanks()

    power = (spec.real * spec.real + spec.imag * spec.imag).astype(np.float32)
    erb_db = 10.0 * np.log10(power @ fb_fwd + 1e-10)

    mean_state = np.linspace(-60.0, -90.0, NB_ERB, dtype=np.float32)
    feat_erb = np.empty((t_steps, NB_ERB), dtype=np.float32)
    one_m_a = 1.0 - ALPHA
    for t in range(t_steps):
        mean_state = erb_db[t] * one_m_a + mean_state * ALPHA
        feat_erb[t] = (erb_db[t] - mean_state) / 40.0

    spec_df = spec[:, :NB_DF]
    mag_df = np.abs(spec_df).astype(np.float32)
    unit_state = np.linspace(0.001, 0.0001, NB_DF, dtype=np.float32)
    feat_spec_c = np.empty((t_steps, NB_DF), dtype=np.complex64)
    for t in range(t_steps):
        unit_state = mag_df[t] * one_m_a + unit_state * ALPHA
        feat_spec_c[t] = spec_df[t] / np.sqrt(np.maximum(unit_state, 1e-12))

    # Apply conv_lookahead=2 shift matching nn.ConstantPad2d((0,0,-2,2), 0)
    if CONV_LOOKAHEAD > 0 and t_steps > CONV_LOOKAHEAD:
        feat_erb = np.pad(feat_erb[CONV_LOOKAHEAD:], ((0, CONV_LOOKAHEAD), (0, 0)))
        feat_spec_c = np.pad(feat_spec_c[CONV_LOOKAHEAD:], ((0, CONV_LOOKAHEAD), (0, 0)))

    f_erb = feat_erb[np.newaxis, np.newaxis, :, :].astype(np.float32)
    f_spec = np.stack([feat_spec_c.real, feat_spec_c.imag], axis=0)[np.newaxis, :, :, :].astype(
        np.float32
    )
    return f_erb, f_spec


def _denoise_channel_df3(
    mono_48k: Any,
    cancel_event: threading.Event | None = None,
    progress_cb: Callable[[float], None] | None = None,
    atten_lim_db: float | None = None,
) -> Any:
    total_samples = int(len(mono_48k))
    seg_max = 90 * SR
    if total_samples > seg_max:
        seg_n = 60 * SR
        ov_n = SR
        step_n = seg_n - ov_n
        out = np.zeros(total_samples, dtype=np.float32)
        fade_in = (0.5 * (1.0 - np.cos(np.pi * np.linspace(0.0, 1.0, ov_n, dtype=np.float32)))).astype(np.float32)
        fade_out = 1.0 - fade_in
        pos = 0
        while pos < total_samples:
            end = min(total_samples, pos + seg_n)
            seg_out = _denoise_channel_df3(
                mono_48k[pos:end],
                cancel_event,
                (lambda f, p=pos, e=end: progress_cb((p + f * (e - p)) / total_samples)) if progress_cb else None,
                atten_lim_db=atten_lim_db,
            )
            if pos == 0:
                out[:end] = seg_out
            else:
                ov = min(ov_n, len(seg_out))
                out[pos : pos + ov] = out[pos : pos + ov] * fade_out[:ov] + seg_out[:ov] * fade_in[:ov]
                if len(seg_out) > ov:
                    out[pos + ov : end] = seg_out[ov:]
            if end >= total_samples:
                break
            pos += step_n
        return out

    enc_s, erb_s, df_s = _get_sessions()
    spec, orig_len = _stft(mono_48k)
    t_steps = spec.shape[0]
    f_erb, f_spec = _extract_features(spec)

    # Chunk long tracks along time axis (1500 frames = 15s per chunk, 100-frame overlap)
    chunk_t = 1500
    overlap_t = 100
    step_t = chunk_t - overlap_t

    m_full = np.empty((t_steps, NB_ERB), dtype=np.float32)
    c_full = np.empty((t_steps, NB_DF, DF_ORDER, 2), dtype=np.float32)
    cpu_sessions: tuple[Any, Any, Any] | None = None

    def _run_df3_chunk(erb_in: Any, spec_in: Any) -> tuple[Any, Any]:
        nonlocal cpu_sessions
        t_chunk = erb_in.shape[2]
        if cpu_sessions is None:
            try:
                with _DML_LOCK:
                    e0, e1, e2, e3, emb, c0, _ = enc_s.run(None, {"feat_erb": erb_in, "feat_spec": spec_in})
                    m_res = erb_s.run(None, {"emb": emb, "e3": e3, "e2": e2, "e1": e1, "e0": e0})[0][0, 0]
                    c_res = df_s.run(None, {"emb": emb, "c0": c0})[0][0].reshape(t_chunk, NB_DF, DF_ORDER, 2)
                if np.all(np.isfinite(m_res)) and np.all(np.isfinite(c_res)):
                    return m_res, c_res
            except Exception:
                pass
            opts = ort.SessionOptions()
            opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            opts.intra_op_num_threads = _CPU_THREADS
            opts.inter_op_num_threads = 1
            cpu_sessions = (
                ort.InferenceSession(str(ENC_PATH), sess_options=opts, providers=["CPUExecutionProvider"]),
                ort.InferenceSession(str(ERB_DEC_PATH), sess_options=opts, providers=["CPUExecutionProvider"]),
                ort.InferenceSession(str(DF_DEC_PATH), sess_options=opts, providers=["CPUExecutionProvider"]),
            )
        ce, cr, cd = cpu_sessions
        e0, e1, e2, e3, emb, c0, _ = ce.run(None, {"feat_erb": erb_in, "feat_spec": spec_in})
        m_res = cr.run(None, {"emb": emb, "e3": e3, "e2": e2, "e1": e1, "e0": e0})[0][0, 0]
        c_res = cd.run(None, {"emb": emb, "c0": c0})[0][0].reshape(t_chunk, NB_DF, DF_ORDER, 2)
        return m_res, c_res

    if t_steps <= chunk_t:
        m_out, c_out = _run_df3_chunk(f_erb, f_spec)
        m_full[:] = m_out
        c_full[:] = c_out
        if progress_cb:
            progress_cb(1.0)
    else:
        total_chunks = max(1, (t_steps - chunk_t + step_t - 1) // step_t + 1)
        fade_in_t = (0.5 * (1.0 - np.cos(np.pi * np.linspace(0.0, 1.0, overlap_t, dtype=np.float32))))[:, np.newaxis]
        fade_out_t = 1.0 - fade_in_t
        pos = 0
        idx = 0
        while pos < t_steps:
            if cancel_event and cancel_event.is_set():
                raise InterruptedError("Đã hủy")
            end = min(t_steps, pos + chunk_t)
            m_out, coefs_out = _run_df3_chunk(f_erb[:, :, pos:end, :], f_spec[:, :, pos:end, :])
            if pos == 0:
                m_full[pos:end] = m_out
                c_full[pos:end] = coefs_out
            else:
                ov = min(overlap_t, end - pos)
                fi = fade_in_t[:ov]
                fo = fade_out_t[:ov]
                m_full[pos : pos + ov] = m_full[pos : pos + ov] * fo + m_out[:ov] * fi
                c_full[pos : pos + ov] = (
                    c_full[pos : pos + ov] * fo[:, :, np.newaxis, np.newaxis]
                    + coefs_out[:ov] * fi[:, :, np.newaxis, np.newaxis]
                )
                if (end - pos) > ov:
                    m_full[pos + ov : end] = m_out[ov:]
                    c_full[pos + ov : end] = coefs_out[ov:]
            idx += 1
            if progress_cb:
                progress_cb(min(1.0, idx / total_chunks))
            if end >= t_steps:
                break
            pos += step_t

    _, fb_inv = _erb_filterbanks()
    gain_full = np.clip(m_full @ fb_inv, 0.0, 1.0)
    # Official DeepFilterNet post-filter (beta=0.02) suppresses residual musical noise
    beta = 0.02
    pi_val = gain_full * np.sin(np.minimum(gain_full * (np.pi / 2.0), np.pi / 2.0))
    gain_pf = (1.0 + beta) * gain_full / (1.0 + beta * np.square(gain_full / np.maximum(pi_val, 1e-6)))
    gain_full = np.clip(np.where(gain_full > 1e-4, gain_pf, 0.0), 0.0, 1.0)
    spec_enh = (spec * gain_full).astype(np.complex64)

    # Apply 5-tap complex deep filter to 0..96 bins (0..4.8 kHz) with lookahead=2
    pad_l = DF_ORDER - 1 - DF_LOOKAHEAD  # 2
    pad_r = DF_LOOKAHEAD  # 2
    spec_df_pad = np.pad(spec[:, :NB_DF], ((pad_l, pad_r), (0, 0)))
    coefs_c = (c_full[..., 0] + 1j * c_full[..., 1]).astype(np.complex64)
    df_acc = np.zeros((t_steps, NB_DF), dtype=np.complex64)
    for k in range(DF_ORDER):
        df_acc += spec_df_pad[k : k + t_steps] * coefs_c[:, :, k]
    spec_enh[:, :NB_DF] = df_acc

    if atten_lim_db is not None and atten_lim_db > 0.0:
        lim = 10.0 ** (-atten_lim_db / 20.0)
        spec_enh = (spec_enh * (1.0 - lim) + spec * lim).astype(np.complex64)

    return _istft(spec_enh, orig_len)


def _decode_48k_f32(source: Path, channels: int) -> Any:
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise RuntimeError("Không tìm thấy FFmpeg.")
    res = subprocess.run(
        [
            ffmpeg, "-hide_banner", "-loglevel", "error", "-nostdin",
            "-i", str(source), "-f", "f32le", "-ac", str(channels), "-ar", str(SR), "pipe:1",
        ],
        capture_output=True,
        creationflags=_SUBPROCESS_FLAGS,
    )
    if res.returncode:
        raise RuntimeError(res.stderr.decode("utf-8", "replace").strip() or "FFmpeg decode thất bại")
    pcm = np.frombuffer(res.stdout, dtype=np.float32)
    return pcm.reshape(-1, channels)


def _encode_48k_wav(audio_lr: Any, dest_wav: Path, channels: int) -> Path:
    dest_wav.parent.mkdir(parents=True, exist_ok=True)
    arr = np.ascontiguousarray(audio_lr, dtype="<f4")
    nbytes = int(arr.nbytes)
    if nbytes <= 3_500_000_000:
        hdr = struct.pack(
            "<4sI4s4sIHHIIHH4sI",
            b"RIFF", 36 + nbytes, b"WAVE", b"fmt ", 16, 3, channels, SR, SR * channels * 4, channels * 4, 32, b"data", nbytes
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
            raise RuntimeError("Ghi WAV float32 DFNet3 thất bại")
        return dest_wav

    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise RuntimeError("Không tìm thấy FFmpeg.")
    cmd = [
        ffmpeg, "-hide_banner", "-loglevel", "error", "-nostdin", "-y",
        "-f", "f32le", "-ar", str(SR), "-ac", str(channels), "-i", "pipe:0",
        "-c:a", "pcm_f32le", "-rf64", "auto", str(dest_wav),
    ]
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
        raise RuntimeError(err_msg or "FFmpeg encode WAV thất bại hoặc tệp bị rỗng")
    return dest_wav


def _probe_duration_sec(source: Path) -> float:
    ffprobe = shutil.which("ffprobe")
    if not ffprobe:
        return 0.0
    try:
        res = subprocess.run(
            [ffprobe, "-v", "error", "-show_entries", "format=duration",
             "-of", "default=noprint_wrappers=1:nokey=1", str(source)],
            capture_output=True, text=True, creationflags=_SUBPROCESS_FLAGS,
        )
        return max(0.0, float((res.stdout or "").strip()))
    except Exception:
        return 0.0


def run_df3(
    source: Path,
    dest_wav: Path,
    channels: int = 2,
    cancel_event: threading.Event | None = None,
    progress_cb: Callable[[float, str], None] | None = None,
    atten_lim_db: float | None = None,
) -> Path:
    """Run full-band 48 kHz DeepFilterNet3 denoising on source and write 48 kHz WAV."""
    if not is_available():
        raise RuntimeError(
            "Thiếu onnxruntime hoặc models/df3/{enc,erb_dec,df_dec}.onnx để chạy DeepFilterNet3."
        )
    ch = max(1, min(2, int(channels or 2)))
    dur = _probe_duration_sec(source)
    if 0.0 < dur <= 120.0:
        pcm = _decode_48k_f32(source, ch)
        out_channels: list[Any] = []
        for c_idx in range(ch):
            def _on_ch(frac: float, ci: int = c_idx) -> None:
                if progress_cb:
                    progress_cb(min(99.9, ((ci + frac) / ch) * 100.0), "DFNet3")

            out_channels.append(
                _denoise_channel_df3(pcm[:, c_idx], cancel_event, _on_ch, atten_lim_db=atten_lim_db)
            )
        stacked = np.stack(out_channels, axis=1)
        return _encode_48k_wav(stacked, dest_wav, ch)

    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise RuntimeError("Không tìm thấy FFmpeg.")
    dest_wav.parent.mkdir(parents=True, exist_ok=True)
    seg_samples = 60 * SR
    ov_samples = SR
    step_samples = seg_samples - ov_samples
    frame_bytes = ch * 4
    fade_in = (0.5 * (1.0 - np.cos(np.pi * np.linspace(0.0, 1.0, ov_samples, dtype=np.float32))))[:, np.newaxis]
    fade_out = 1.0 - fade_in

    dec_proc = subprocess.Popen(
        [ffmpeg, "-hide_banner", "-loglevel", "error", "-nostdin", "-i", str(source),
         "-f", "f32le", "-ac", str(ch), "-ar", str(SR), "pipe:1"],
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, creationflags=_SUBPROCESS_FLAGS,
    )
    enc_proc = subprocess.Popen(
        [ffmpeg, "-hide_banner", "-loglevel", "error", "-nostdin", "-y",
         "-f", "f32le", "-ar", str(SR), "-ac", str(ch), "-i", "pipe:0",
         "-c:a", "pcm_f32le", "-rf64", "auto", str(dest_wav)],
        stdin=subprocess.PIPE, stderr=subprocess.PIPE, creationflags=_SUBPROCESS_FLAGS,
    )

    def _read_exact_frames(pipe: Any, n_frames: int) -> bytes:
        want = n_frames * frame_bytes
        buf = bytearray()
        while len(buf) < want:
            chunk = pipe.read(want - len(buf))
            if not chunk:
                break
            buf.extend(chunk)
        return bytes(buf)

    def _write_frames(pipe: Any, arr: Any) -> None:
        arr_f32 = np.ascontiguousarray(arr, dtype="<f4")
        block = 65536
        for s in range(0, len(arr_f32), block):
            pipe.write(arr_f32[s : s + block].tobytes())

    total_est = max(1, int(dur * SR)) if dur > 0.0 else 0
    processed_samples = 0
    prev_tail: Any = None
    in_overlap: Any = None

    try:
        assert dec_proc.stdout is not None and enc_proc.stdin is not None
        while True:
            if cancel_event and cancel_event.is_set():
                raise InterruptedError("Đã hủy")
            need = seg_samples if in_overlap is None else step_samples
            raw = _read_exact_frames(dec_proc.stdout, need)
            usable = (len(raw) // frame_bytes) * frame_bytes
            new_pcm = np.frombuffer(raw[:usable], dtype="<f4").reshape(-1, ch) if usable else np.zeros((0, ch), dtype=np.float32)

            if in_overlap is None:
                win_pcm = new_pcm
                eof = len(new_pcm) < need
            else:
                if len(new_pcm) == 0:
                    if prev_tail is not None and len(prev_tail):
                        _write_frames(enc_proc.stdin, prev_tail)
                        prev_tail = None
                    break
                win_pcm = np.concatenate([in_overlap, new_pcm], axis=0)
                eof = len(new_pcm) < step_samples

            if len(win_pcm) == 0:
                break

            out_cols = []
            for c_idx in range(ch):
                out_cols.append(_denoise_channel_df3(win_pcm[:, c_idx], cancel_event, None, atten_lim_db=atten_lim_db))
            win_out = np.stack(out_cols, axis=1)

            if prev_tail is None:
                if eof or len(win_out) <= ov_samples:
                    _write_frames(enc_proc.stdin, win_out)
                else:
                    _write_frames(enc_proc.stdin, win_out[:-ov_samples])
                    prev_tail = win_out[-ov_samples:].copy()
            else:
                ov = min(ov_samples, len(prev_tail), len(win_out))
                blended = prev_tail[:ov] * fade_out[:ov] + win_out[:ov] * fade_in[:ov]
                _write_frames(enc_proc.stdin, blended)
                if eof:
                    if len(win_out) > ov:
                        _write_frames(enc_proc.stdin, win_out[ov:])
                    prev_tail = None
                elif len(win_out) > ov + ov_samples:
                    _write_frames(enc_proc.stdin, win_out[ov:-ov_samples])
                    prev_tail = win_out[-ov_samples:].copy()
                else:
                    prev_tail = win_out[ov:].copy()

            if eof:
                break
            in_overlap = win_pcm[-ov_samples:].copy()
            processed_samples += len(new_pcm)
            if progress_cb and total_est > 0:
                progress_cb(min(99.0, (processed_samples / total_est) * 100.0), "DFNet3")

        if prev_tail is not None and len(prev_tail):
            _write_frames(enc_proc.stdin, prev_tail)
        enc_proc.stdin.close()
        dec_err = dec_proc.stderr.read().decode("utf-8", "replace").strip() if dec_proc.stderr else ""
        enc_err = enc_proc.stderr.read().decode("utf-8", "replace").strip() if enc_proc.stderr else ""
        dec_rc = dec_proc.wait()
        enc_rc = enc_proc.wait()
        if dec_rc != 0:
            raise RuntimeError(dec_err or "FFmpeg decode DFNet3 thất bại")
        if enc_rc != 0 or not dest_wav.is_file():
            raise RuntimeError(enc_err or "FFmpeg encode WAV DFNet3 thất bại")
        if progress_cb:
            progress_cb(100.0, "DFNet3")
        return dest_wav
    except Exception:
        for p in (dec_proc, enc_proc):
            try:
                p.kill()
                p.wait()
            except Exception:
                pass
        dest_wav.unlink(missing_ok=True)
        raise
