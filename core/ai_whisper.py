from __future__ import annotations

from functools import lru_cache
import gc
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import threading
from typing import Any

try:
    import numpy as np
except ImportError:  # pragma: no cover - optional dependency
    np = None  # type: ignore[assignment]
try:
    import onnxruntime as ort
except ImportError:  # pragma: no cover - optional runtime
    ort = None  # type: ignore[assignment]

WHISPER_DIR = Path(__file__).resolve().parent.parent / "models" / "whisper"
ENC_PATH = WHISPER_DIR / "encoder_model_int8.onnx"
DEC_PATH = WHISPER_DIR / "decoder_model_merged_int8.onnx"
VOCAB_PATH = WHISPER_DIR / "vocab.json"
ADDED_PATH = WHISPER_DIR / "added_tokens.json"

_SUBPROCESS_FLAGS = getattr(subprocess, "CREATE_NO_WINDOW", 0) if os.name == "nt" else 0
_SR = 16000
_N_FFT = 400
_HOP = 160
_N_MELS = 80
_CHUNK_SEC = 30
_CHUNK_SAMPLES = _SR * _CHUNK_SEC  # 480,000
_N_FRAMES = 3000

_EOT = 50257
_SOT = 50258
_TRANSCRIBE = 50359
_NO_TIMESTAMPS = 50363
_TS_BEGIN = 50364
_TS_END = 51864
_LANG_START = 50259
_LANG_END = 50358

_HALLUCINATION_PHRASES = (
    "cảm ơn các bạn đã xem",
    "cám ơn các bạn đã xem",
    "đăng ký kênh",
    "hãy đăng ký",
    "thank you for watching",
    "thanks for watching",
    "please subscribe",
    "subtitles by",
    "amara.org",
    "mbc 뉴스",
    "ご視聴ありがとう",
)


def _is_hallucinated_lyric(text: str) -> bool:
    """Return True if a transcribed line is likely Whisper silence/instrumental hallucination."""
    s = (text or "").strip()
    if not s or len(s) < 2:
        return True
    stripped = s.strip("♪♫•·.,!?;:\"'`~-()[] ")
    if not stripped:
        return True
    low = s.lower()
    if any(p in low for p in _HALLUCINATION_PHRASES):
        return True
    words = low.split()
    if len(words) >= 6 and (len(set(words)) / float(len(words))) < 0.35:
        return True
    return False


def is_available() -> bool:
    """Return True if Whisper int8 ONNX encoder/decoder and vocab files are ready."""
    return (
        np is not None
        and ort is not None
        and ENC_PATH.is_file()
        and DEC_PATH.is_file()
        and VOCAB_PATH.is_file()
    )


@lru_cache(maxsize=1)
def _get_sessions() -> tuple[Any, Any]:
    if not is_available():
        raise RuntimeError("Thiếu onnxruntime hoặc models/whisper/* để chạy Whisper AI.")
    opts = ort.SessionOptions()
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    opts.intra_op_num_threads = max(2, min(6, (os.cpu_count() or 4) - 2))
    opts.inter_op_num_threads = 1
    enc = ort.InferenceSession(str(ENC_PATH), sess_options=opts, providers=["CPUExecutionProvider"])
    dec = ort.InferenceSession(str(DEC_PATH), sess_options=opts, providers=["CPUExecutionProvider"])
    return enc, dec


def clear_cache() -> None:
    _get_sessions.cache_clear()
    gc.collect()


@lru_cache(maxsize=1)
def _load_id_to_token_and_byte_decoder() -> tuple[dict[int, str], dict[str, int]]:
    vocab = json.loads(VOCAB_PATH.read_text(encoding="utf-8"))
    id_to_tok = {int(v): k for k, v in vocab.items()}

    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    byte_decoder = {chr(c): b for b, c in zip(bs, cs)}
    return id_to_tok, byte_decoder


def _decode_tokens(token_ids: list[int]) -> str:
    id_to_tok, byte_decoder = _load_id_to_token_and_byte_decoder()
    pieces = [id_to_tok[t] for t in token_ids if t in id_to_tok]
    raw_bytes = bytearray()
    for p in pieces:
        for ch in p:
            if ch in byte_decoder:
                raw_bytes.append(byte_decoder[ch])
    return raw_bytes.decode("utf-8", errors="replace").strip()


@lru_cache(maxsize=1)
def _mel_filterbank() -> Any:
    """Slaney-normalized 80-bin mel filterbank (80, 201) matching openai/whisper."""
    def _hz_to_mel(hz: Any) -> Any:
        f_sp = 200.0 / 3.0
        min_log_hz = 1000.0
        min_log_mel = min_log_hz / f_sp
        logstep = math.log(6.4) / 27.0
        hz = np.atleast_1d(np.asarray(hz, dtype=np.float64))
        mels = hz / f_sp
        mask = hz >= min_log_hz
        mels[mask] = min_log_mel + np.log(hz[mask] / min_log_hz) / logstep
        return mels

    def _mel_to_hz(mels: Any) -> Any:
        f_sp = 200.0 / 3.0
        min_log_hz = 1000.0
        min_log_mel = min_log_hz / f_sp
        logstep = math.log(6.4) / 27.0
        mels = np.atleast_1d(np.asarray(mels, dtype=np.float64))
        freqs = f_sp * mels
        mask = mels >= min_log_mel
        freqs[mask] = min_log_hz * np.exp(logstep * (mels[mask] - min_log_mel))
        return freqs

    n_freqs = _N_FFT // 2 + 1  # 201
    fft_freqs = np.linspace(0.0, _SR / 2.0, n_freqs)
    m_min = float(_hz_to_mel(0.0)[0])
    m_max = float(_hz_to_mel(_SR / 2.0)[0])
    mel_pts = np.linspace(m_min, m_max, _N_MELS + 2)
    f_pts = _mel_to_hz(mel_pts)
    f_diff = np.diff(f_pts)
    ramps = f_pts[:, None] - fft_freqs[None, :]
    weights = np.zeros((_N_MELS, n_freqs), dtype=np.float64)
    for i in range(_N_MELS):
        lower = -ramps[i] / f_diff[i]
        upper = ramps[i + 2] / f_diff[i + 1]
        weights[i] = np.maximum(0.0, np.minimum(lower, upper))
    enorm = 2.0 / (f_pts[2 : _N_MELS + 2] - f_pts[:_N_MELS])
    weights *= enorm[:, None]
    return weights.astype(np.float32)


@lru_cache(maxsize=1)
def _hann_400() -> Any:
    return (0.5 - 0.5 * np.cos(2.0 * np.pi * np.arange(_N_FFT, dtype=np.float64) / _N_FFT)).astype(np.float32)


def _log_mel_30s(chunk_480k: Any) -> Any:
    """Compute [1, 80, 3000] normalized log-mel spectrogram for a 30s 16 kHz mono chunk."""
    if len(chunk_480k) < _CHUNK_SAMPLES:
        chunk_480k = np.pad(chunk_480k, (0, _CHUNK_SAMPLES - len(chunk_480k)))
    else:
        chunk_480k = chunk_480k[:_CHUNK_SAMPLES]
    pad = _N_FFT // 2
    padded = np.pad(chunk_480k, (pad, pad), mode="reflect")
    frames = np.lib.stride_tricks.sliding_window_view(padded, _N_FFT)[::_HOP][:_N_FRAMES]
    stft = np.fft.rfft(frames * _hann_400()[None, :], n=_N_FFT, axis=1)
    magnitudes = (stft.real ** 2 + stft.imag ** 2).T  # (201, 3000)
    mel_spec = _mel_filterbank() @ magnitudes         # (80, 3000)
    log_spec = np.log10(np.maximum(mel_spec, 1e-10))
    log_spec = np.maximum(log_spec, log_spec.max() - 8.0)
    log_spec = (log_spec + 4.0) / 4.0
    return log_spec[np.newaxis, :, :].astype(np.float32)


def _decode_16k_mono(source: Path) -> Any:
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise RuntimeError("Không tìm thấy FFmpeg trong PATH.")
    cmd = [
        ffmpeg, "-hide_banner", "-nostdin", "-v", "error",
        "-i", str(source), "-vn", "-sn", "-dn",
        "-af", f"aresample={_SR}", "-ac", "1",
        "-f", "f32le", "-acodec", "pcm_f32le", "pipe:1",
    ]
    res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, creationflags=_SUBPROCESS_FLAGS)
    if res.returncode != 0 or not res.stdout:
        return np.zeros(0, dtype=np.float32)
    n = len(res.stdout) // 4
    return np.frombuffer(res.stdout[: n * 4], dtype="<f4").copy()


def _detect_language(dec: Any, enc_hidden: Any, dec_in_names: list[str]) -> int:
    empty_kv = {name: np.zeros((1, 8, 0, 64), dtype=np.float32) for name in dec_in_names[2:-1]}
    feeds: dict[str, Any] = {
        dec_in_names[0]: np.array([[_SOT]], dtype=np.int64),
        dec_in_names[1]: enc_hidden,
        **empty_kv,
        dec_in_names[-1]: np.array([False], dtype=bool),
    }
    logits = dec.run(None, feeds)[0][0, -1]
    lang_slice = logits[_LANG_START:_LANG_END]
    return _LANG_START + int(np.argmax(lang_slice))


def _decode_chunk_tokens(enc: Any, dec: Any, mel: Any, lang_tok: int, max_tokens: int = 224) -> list[int]:
    enc_hidden = enc.run(None, {enc.get_inputs()[0].name: mel})[0]
    dec_in_names = [i.name for i in dec.get_inputs()]
    dec_out_names = [o.name for o in dec.get_outputs()]

    if lang_tok <= 0:
        lang_tok = _detect_language(dec, enc_hidden, dec_in_names)

    prompt = [_SOT, lang_tok, _TRANSCRIBE]
    kv_names = dec_in_names[2:-1]
    feeds: dict[str, Any] = {
        dec_in_names[0]: np.array([prompt], dtype=np.int64),
        dec_in_names[1]: enc_hidden,
        **{name: np.zeros((1, 8, 0, 64), dtype=np.float32) for name in kv_names},
        dec_in_names[-1]: np.array([False], dtype=bool),
    }

    generated: list[int] = []
    enc_kv_cache: dict[str, Any] = {}

    for step in range(max_tokens):
        outs = dec.run(dec_out_names, feeds)
        logits = outs[0][0, -1].copy()
        # Suppress non-timestamp special tokens except EOT and timestamps
        logits[_SOT:_TS_BEGIN] = -1e9
        if step == 0:
            # First generated token must be timestamp >= <|0.00|>
            logits[:_TS_BEGIN] = -1e9
        next_tok = int(np.argmax(logits))
        if next_tok == _EOT:
            break
        generated.append(next_tok)
        text_toks = [t for t in generated if t < _TS_BEGIN]
        if len(text_toks) >= 4 and len(set(text_toks[-4:])) == 1:
            break
        if len(text_toks) >= 8 and text_toks[-8:-6] == text_toks[-6:-4] == text_toks[-4:-2] == text_toks[-2:]:
            break

        # Update KV cache for next autoregressive step
        present_tensors = outs[1:]
        if step == 0:
            for idx, name in enumerate(kv_names):
                if ".encoder." in name:
                    enc_kv_cache[name] = present_tensors[idx]
        next_kv: dict[str, Any] = {}
        for idx, name in enumerate(kv_names):
            next_kv[name] = enc_kv_cache[name] if ".encoder." in name else present_tensors[idx]

        feeds = {
            dec_in_names[0]: np.array([[next_tok]], dtype=np.int64),
            dec_in_names[1]: enc_hidden,
            **next_kv,
            dec_in_names[-1]: np.array([True], dtype=bool),
        }
    return generated


def _format_lrc_time(sec: float) -> str:
    sec = max(0.0, float(sec))
    mm = int(sec // 60)
    ss = sec - mm * 60
    return f"[{mm:02d}:{ss:05.2f}]"


def transcribe_to_lrc(
    source: Path,
    *,
    title: str = "",
    artist: str = "",
    language: str = "auto",
    cancel_event: threading.Event | None = None,
) -> str:
    """Transcribe vocal/audio to timestamped LRC text using Whisper Base int8 ONNX."""
    if not is_available() or not source.is_file():
        return ""
    pcm = _decode_16k_mono(source)
    if len(pcm) < _SR:
        return ""

    enc, dec = _get_sessions()
    lang_tok = 0
    if language == "vi":
        lang_tok = 50278
    elif language == "en":
        lang_tok = 50259

    lines_out: list[str] = []
    if title.strip():
        lines_out.append(f"[ti:{title.strip()}]")
    if artist.strip():
        lines_out.append(f"[ar:{artist.strip()}]")

    last_clean = ""
    total = len(pcm)
    for start in range(0, total, _CHUNK_SAMPLES):
        if cancel_event is not None and cancel_event.is_set():
            break
        chunk = pcm[start : start + _CHUNK_SAMPLES]
        if float(np.sqrt(np.mean(chunk * chunk))) < 0.004:
            continue
        mel = _log_mel_30s(chunk)
        if lang_tok <= 0:
            dec_in_names = [i.name for i in dec.get_inputs()]
            enc_h = enc.run(None, {enc.get_inputs()[0].name: mel})[0]
            lang_tok = _detect_language(dec, enc_h, dec_in_names)
        toks = _decode_chunk_tokens(enc, dec, mel, lang_tok)
        offset_sec = start / float(_SR)

        cur_start: float | None = None
        buf_toks: list[int] = []
        for t in toks:
            if _TS_BEGIN <= t <= _TS_END:
                ts_sec = offset_sec + (t - _TS_BEGIN) * 0.02
                if cur_start is None:
                    cur_start = ts_sec
                elif buf_toks:
                    txt = _decode_tokens(buf_toks)
                    if txt and len(txt) >= 2 and txt.lower() != last_clean.lower() and not _is_hallucinated_lyric(txt):
                        lines_out.append(f"{_format_lrc_time(cur_start)} {txt}")
                        last_clean = txt
                    buf_toks.clear()
                    cur_start = None
                else:
                    cur_start = ts_sec
            else:
                buf_toks.append(t)
        if buf_toks and cur_start is not None:
            txt = _decode_tokens(buf_toks)
            if txt and len(txt) >= 2 and txt.lower() != last_clean.lower() and not _is_hallucinated_lyric(txt):
                lines_out.append(f"{_format_lrc_time(cur_start)} {txt}")
                last_clean = txt

    # Ensure at least 1 lyric line was produced (beyond [ti:]/[ar:] headers)
    clear_cache()
    lyric_only = [ln for ln in lines_out if not ln.startswith(("[ti:", "[ar:"))]
    if not lyric_only:
        return ""
    return "\n".join(lines_out) + "\n"
