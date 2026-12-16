"""Loudness-Matched Seamless A/B & ABX Blind Audio Previewer (WinMM + FFmpeg)."""

from __future__ import annotations

import math
import os
from pathlib import Path
import random
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
from typing import Any
import wave

import numpy as np

_ROOT_DIR = Path(__file__).resolve().parent.parent
if str(_ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(_ROOT_DIR))

_SUBPROCESS_FLAGS = getattr(subprocess, "CREATE_NO_WINDOW", 0) if os.name == "nt" else 0
_SR = 48000
_CH = 2


def abx_p_value(correct: int, trials: int) -> float:
    """Return exact one-tailed binomial p-value for ABX blind test (H0: p = 0.5)."""
    if trials <= 0:
        return 1.0
    c = max(0, min(trials, int(correct)))
    return sum(math.comb(trials, k) for k in range(c, trials + 1)) / float(2**trials)


def _probe_duration(path: Path) -> float:
    ffprobe = shutil.which("ffprobe")
    if not ffprobe:
        return 0.0
    try:
        res = subprocess.run(
            [ffprobe, "-v", "error", "-show_entries", "format=duration", "-of", "default=nk=1:nw=1", str(path)],
            capture_output=True, text=True, creationflags=_SUBPROCESS_FLAGS,
        )
        return max(0.0, float((res.stdout or "").strip() or "0"))
    except Exception:
        return 0.0


def _normalize_clip(
    source: Path,
    dest_wav: Path,
    start_sec: float = 0.0,
    dur_sec: float = 20.0,
    target_lufs: float = -16.0,
) -> Path:
    """Extract a loudness-matched WAV clip (-16 LUFS) for unbiased A/B listening."""
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise RuntimeError("Cần cài FFmpeg trong PATH.")
    cmd = [
        ffmpeg, "-hide_banner", "-nostdin", "-y", "-v", "error",
        "-ss", f"{max(0.0, start_sec):.2f}", "-t", f"{max(1.0, dur_sec):.2f}",
        "-i", str(source),
        "-map", "0:a:0", "-vn",
        "-af", f"loudnorm=I={target_lufs:.1f}:TP=-1.5:LRA=11",
        "-ar", str(_SR), "-ac", str(_CH), "-c:a", "pcm_s16le",
        str(dest_wav),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", creationflags=_SUBPROCESS_FLAGS)
    if res.returncode or not dest_wav.is_file() or dest_wav.stat().st_size < 1024:
        raise RuntimeError((res.stderr or "").strip() or f"Không chuẩn hóa được đoạn nghe thử cho {source.name}")
    return dest_wav


def _load_wav_int16(path: Path) -> np.ndarray:
    with wave.open(str(path), "rb") as wf:
        ch = wf.getnchannels()
        raw = wf.readframes(wf.getnframes())
    arr = np.frombuffer(raw, dtype=np.int16).reshape(-1, ch)
    if ch == 1:
        arr = np.repeat(arr, 2, axis=1)
    elif ch > 2:
        arr = arr[:, :2]
    return np.ascontiguousarray(arr, dtype=np.int16)


def _guess_sibling_output(src: Path) -> Path | None:
    """Look for a likely upsampled sibling next to src (e.g. *_auto*.flac)."""
    for pat in (f"{src.stem}_auto*.flac", f"{src.stem}_*.flac", f"{src.stem}_*.m4a", f"{src.stem}*.wav"):
        for cand in sorted(src.parent.glob(pat)):
            if cand.resolve() != src.resolve():
                return cand
    return None


class _WinMMSeamlessPlayer:
    """Zero-gap A/B/X audio player using Windows waveOut with 10ms crossfade at exact sample."""

    _BUF_FRAMES = 1200  # 25 ms at 48 kHz
    _N_BUFS = 4
    _XFADE_FRAMES = 480  # 10 ms crossfade

    def __init__(self, pcm_a: np.ndarray, pcm_b: np.ndarray) -> None:
        if os.name != "nt":
            raise RuntimeError("WinMM only supported on Windows")
        import ctypes
        from ctypes import wintypes

        class _WAVEFORMATEX(ctypes.Structure):
            _fields_ = [
                ("wFormatTag", wintypes.WORD),
                ("nChannels", wintypes.WORD),
                ("nSamplesPerSec", wintypes.DWORD),
                ("nAvgBytesPerSec", wintypes.DWORD),
                ("nBlockAlign", wintypes.WORD),
                ("wBitsPerSample", wintypes.WORD),
                ("cbSize", wintypes.WORD),
            ]

        class _WAVEHDR(ctypes.Structure):
            _fields_ = [
                ("lpData", ctypes.c_void_p),
                ("dwBufferLength", wintypes.DWORD),
                ("dwBytesRecorded", wintypes.DWORD),
                ("dwUser", ctypes.c_size_t),
                ("dwFlags", wintypes.DWORD),
                ("dwLoops", wintypes.DWORD),
                ("lpNext", ctypes.c_void_p),
                ("reserved", ctypes.c_size_t),
            ]

        self._ctypes = ctypes
        self._winmm = ctypes.windll.winmm
        self._WAVEHDR = _WAVEHDR
        self._WHDR_DONE = 0x00000001

        self._winmm.waveOutOpen.argtypes = [
            ctypes.POINTER(wintypes.HANDLE), wintypes.UINT, ctypes.POINTER(_WAVEFORMATEX),
            ctypes.c_size_t, ctypes.c_size_t, wintypes.DWORD,
        ]
        self._winmm.waveOutOpen.restype = wintypes.UINT
        self._winmm.waveOutPrepareHeader.argtypes = [wintypes.HANDLE, ctypes.POINTER(_WAVEHDR), wintypes.UINT]
        self._winmm.waveOutPrepareHeader.restype = wintypes.UINT
        self._winmm.waveOutWrite.argtypes = [wintypes.HANDLE, ctypes.POINTER(_WAVEHDR), wintypes.UINT]
        self._winmm.waveOutWrite.restype = wintypes.UINT
        self._winmm.waveOutUnprepareHeader.argtypes = [wintypes.HANDLE, ctypes.POINTER(_WAVEHDR), wintypes.UINT]
        self._winmm.waveOutUnprepareHeader.restype = wintypes.UINT
        self._winmm.waveOutReset.argtypes = [wintypes.HANDLE]
        self._winmm.waveOutReset.restype = wintypes.UINT
        self._winmm.waveOutClose.argtypes = [wintypes.HANDLE]
        self._winmm.waveOutClose.restype = wintypes.UINT

        n = min(len(pcm_a), len(pcm_b))
        self._pcm_a = pcm_a[:n]
        self._pcm_b = pcm_b[:n]
        self._n_frames = n

        wfx = _WAVEFORMATEX(1, _CH, _SR, _SR * _CH * 2, _CH * 2, 16, 0)
        hwo = wintypes.HANDLE()
        rc = self._winmm.waveOutOpen(ctypes.byref(hwo), 0xFFFFFFFF, ctypes.byref(wfx), 0, 0, 0)
        if rc != 0:
            raise RuntimeError(f"waveOutOpen failed ({rc})")
        self._hwo = hwo

        self._lock = threading.Lock()
        self._pos = 0
        self._slot = "a"
        self._prev_slot = "a"
        self._xfade_rem = 0
        self._playing = False
        self._closed = False
        self._thread = threading.Thread(target=self._audio_loop, daemon=True)
        self._thread.start()

    def duration_sec(self) -> float:
        return self._n_frames / float(_SR)

    def position_sec(self) -> float:
        with self._lock:
            return self._pos / float(_SR)

    def is_playing(self) -> bool:
        with self._lock:
            return self._playing

    def play(self, slot: str) -> None:
        with self._lock:
            target = "b" if slot == "b" else "a"
            if self._playing and target != self._slot:
                self._prev_slot = self._slot
                self._slot = target
                self._xfade_rem = self._XFADE_FRAMES
            else:
                self._slot = target
                self._prev_slot = target
                self._xfade_rem = 0
                if self._pos >= self._n_frames:
                    self._pos = 0
                self._playing = True

    def seek(self, sec: float) -> None:
        with self._lock:
            self._pos = max(0, min(self._n_frames - 1, int(sec * _SR)))
            self._xfade_rem = 0

    def stop(self) -> None:
        with self._lock:
            self._playing = False
            self._pos = 0
            self._xfade_rem = 0
        try:
            self._winmm.waveOutReset(self._hwo)
        except Exception:
            pass

    def _next_block(self) -> bytes | None:
        with self._lock:
            if not self._playing or self._closed:
                return None
            if self._pos >= self._n_frames:
                self._playing = False
                return None
            end = min(self._n_frames, self._pos + self._BUF_FRAMES)
            cur_arr = self._pcm_b if self._slot == "b" else self._pcm_a
            block = cur_arr[self._pos:end].copy()
            if self._xfade_rem > 0:
                prev_arr = self._pcm_b if self._prev_slot == "b" else self._pcm_a
                xf_n = min(len(block), self._xfade_rem)
                done_xf = self._XFADE_FRAMES - self._xfade_rem
                t = ((np.arange(xf_n, dtype=np.float32) + done_xf) / float(self._XFADE_FRAMES))[:, None]
                mixed = (
                    prev_arr[self._pos : self._pos + xf_n].astype(np.float32) * (1.0 - t)
                    + block[:xf_n].astype(np.float32) * t
                )
                block[:xf_n] = np.clip(np.rint(mixed), -32768, 32767).astype(np.int16)
                self._xfade_rem -= xf_n
            self._pos = end
            if len(block) < self._BUF_FRAMES:
                pad = np.zeros((self._BUF_FRAMES - len(block), _CH), dtype=np.int16)
                block = np.concatenate([block, pad], axis=0)
            return block.tobytes()

    def _audio_loop(self) -> None:
        ctypes = self._ctypes
        hdr_size = ctypes.sizeof(self._WAVEHDR)
        slots: list[tuple[Any, Any] | None] = [None] * self._N_BUFS
        idx = 0
        while not self._closed:
            slot_item = slots[idx]
            if slot_item is not None:
                hdr, _buf = slot_item
                if not (hdr.dwFlags & self._WHDR_DONE):
                    time.sleep(0.008)
                    continue
                self._winmm.waveOutUnprepareHeader(self._hwo, ctypes.byref(hdr), hdr_size)
                slots[idx] = None

            raw = self._next_block()
            if raw is None:
                time.sleep(0.015)
                continue

            buf = ctypes.create_string_buffer(raw, len(raw))
            hdr = self._WAVEHDR()
            hdr.lpData = ctypes.cast(buf, ctypes.c_void_p)
            hdr.dwBufferLength = len(raw)
            if self._winmm.waveOutPrepareHeader(self._hwo, ctypes.byref(hdr), hdr_size) == 0:
                if self._winmm.waveOutWrite(self._hwo, ctypes.byref(hdr), hdr_size) == 0:
                    slots[idx] = (hdr, buf)
                else:
                    self._winmm.waveOutUnprepareHeader(self._hwo, ctypes.byref(hdr), hdr_size)
            idx = (idx + 1) % self._N_BUFS

        for slot_item in slots:
            if slot_item is not None:
                hdr, _buf = slot_item
                try:
                    self._winmm.waveOutUnprepareHeader(self._hwo, ctypes.byref(hdr), hdr_size)
                except Exception:
                    pass

    def close(self) -> None:
        self._closed = True
        with self._lock:
            self._playing = False
        try:
            self._winmm.waveOutReset(self._hwo)
        except Exception:
            pass
        if self._thread.is_alive():
            self._thread.join(timeout=0.5)
        try:
            self._winmm.waveOutClose(self._hwo)
        except Exception:
            pass


class _FFplayFallbackPlayer:
    """Fallback A/B/X player using ffplay with wall-clock position seek."""

    def __init__(self, clip_a: Path, clip_b: Path, dur_sec: float) -> None:
        self._clip_a = clip_a
        self._clip_b = clip_b
        self._dur_sec = max(0.1, dur_sec)
        self._proc: subprocess.Popen[Any] | None = None
        self._base_pos = 0.0
        self._t0 = 0.0
        self._playing = False

    def duration_sec(self) -> float:
        return self._dur_sec

    def position_sec(self) -> float:
        if not self._playing:
            return self._base_pos
        return min(self._dur_sec, self._base_pos + max(0.0, time.monotonic() - self._t0))

    def is_playing(self) -> bool:
        return self._playing and self._proc is not None and self._proc.poll() is None

    def play(self, slot: str) -> None:
        cur = self.position_sec()
        if cur >= self._dur_sec - 0.15:
            cur = 0.0
        self._kill()
        ffplay = shutil.which("ffplay")
        if not ffplay:
            return
        clip = self._clip_b if slot == "b" else self._clip_a
        self._base_pos = cur
        self._t0 = time.monotonic()
        self._playing = True
        self._proc = subprocess.Popen(
            [ffplay, "-nodisp", "-autoexit", "-loglevel", "quiet", "-ss", f"{cur:.2f}", str(clip)],
            creationflags=_SUBPROCESS_FLAGS,
        )

    def seek(self, sec: float) -> None:
        self._base_pos = max(0.0, min(self._dur_sec, sec))
        self._t0 = time.monotonic()

    def _kill(self) -> None:
        if self._proc is not None and self._proc.poll() is None:
            try:
                self._proc.terminate()
                self._proc.wait(timeout=1.0)
            except Exception:
                try:
                    self._proc.kill()
                except Exception:
                    pass
        self._proc = None

    def stop(self) -> None:
        self._playing = False
        self._base_pos = 0.0
        self._kill()

    def close(self) -> None:
        self.stop()


class ABPlayerWindow(tk.Toplevel):
    """Dark-mode loudness-matched seamless A/B & 10-trial ABX blind tester."""

    def __init__(self, master: tk.Misc, path_a: Path) -> None:
        super().__init__(master)
        self.title("Nghe thử A/B & ABX cân bằng âm lượng (-16 LUFS)")
        self.geometry("690x490")
        self.minsize(620, 440)
        try:
            from ui.theme import apply_theme, get_active_theme

            apply_theme(self, get_active_theme())
        except Exception:
            self.configure(bg="#f4f6f9")

        self._tmp_ctx = tempfile.TemporaryDirectory(prefix="ab_prev_")
        self._player: _WinMMSeamlessPlayer | _FFplayFallbackPlayer | None = None
        self._clip_a: Path | None = None
        self._clip_b: Path | None = None
        self._blind_swapped = False
        self._tick_job: str | None = None
        self._abx_active = False
        self._abx_trial = 0
        self._abx_total = 10
        self._abx_correct = 0
        self._abx_target = "a"

        dur = _probe_duration(path_a)
        default_ss = max(0.0, dur * 0.4) if dur > 25.0 else 0.0
        sibling = _guess_sibling_output(path_a)

        self.var_a = tk.StringVar(value=str(path_a))
        self.var_b = tk.StringVar(value=str(sibling) if sibling else "")
        self.start_var = tk.StringVar(value=f"{default_ss:.0f}")
        self.dur_var = tk.StringVar(value="20")
        self.blind_var = tk.BooleanVar(value=False)
        self.pos_var = tk.DoubleVar(value=0.0)
        self.time_var = tk.StringVar(value="00:00 / 00:00")
        self.abx_var = tk.StringVar(value="Chế độ ABX 10 lượt: bấm 'Bắt đầu ABX' sau khi chuẩn bị đoạn mẫu.")
        self.status_var = tk.StringVar(value="Chọn Bản A / Bản B rồi bấm '1. Cân bằng âm lượng (-16 LUFS) & Chuẩn bị'.")

        wrap = ttk.Frame(self, padding=14)
        wrap.pack(fill="both", expand=True)

        ttk.Label(wrap, text="So sánh A/B tức thì & ABX Blind Test (-16 LUFS)", font=("Segoe UI", 12, "bold")).pack(anchor="w", pady=(0, 8))

        row_a = ttk.Frame(wrap)
        row_a.pack(fill="x", pady=3)
        ttk.Label(row_a, text="Bản A (Gốc):", width=13).pack(side="left")
        ttk.Entry(row_a, textvariable=self.var_a).pack(side="left", fill="x", expand=True, padx=6)
        ttk.Button(row_a, text="Chọn...", command=lambda: self._pick(self.var_a)).pack(side="left")

        row_b = ttk.Frame(wrap)
        row_b.pack(fill="x", pady=3)
        ttk.Label(row_b, text="Bản B (Sau AI):", width=13).pack(side="left")
        ttk.Entry(row_b, textvariable=self.var_b).pack(side="left", fill="x", expand=True, padx=6)
        ttk.Button(row_b, text="Chọn...", command=lambda: self._pick(self.var_b)).pack(side="left")

        opt_row = ttk.Frame(wrap)
        opt_row.pack(fill="x", pady=8)
        ttk.Label(opt_row, text="Bắt đầu (s):").pack(side="left")
        ttk.Entry(opt_row, textvariable=self.start_var, width=6).pack(side="left", padx=(4, 12))
        ttk.Label(opt_row, text="Thời lượng (s):").pack(side="left")
        ttk.Entry(opt_row, textvariable=self.dur_var, width=5).pack(side="left", padx=(4, 14))
        ttk.Checkbutton(opt_row, text="Trộn ngẫu nhiên A/B (Blind)", variable=self.blind_var).pack(side="left")

        self.prep_btn = ttk.Button(wrap, text="1. Cân bằng âm lượng (-16 LUFS) & Chuẩn bị", style="Accent.TButton", command=self._prepare)
        self.prep_btn.pack(fill="x", pady=(4, 8), ipady=4)

        seek_row = ttk.Frame(wrap)
        seek_row.pack(fill="x", pady=(0, 6))
        self.seek_scale = ttk.Scale(seek_row, from_=0.0, to=20.0, variable=self.pos_var, command=self._on_seek)
        self.seek_scale.pack(side="left", fill="x", expand=True, padx=(0, 8))
        ttk.Label(seek_row, textvariable=self.time_var, width=13, anchor="e").pack(side="left")

        play_row = ttk.Frame(wrap)
        play_row.pack(fill="x", pady=4)
        self.btn_a = ttk.Button(play_row, text="Nghe A [Phím A]", command=lambda: self._play("a"), state="disabled")
        self.btn_a.pack(side="left", fill="x", expand=True, padx=(0, 4), ipady=6)
        self.btn_b = ttk.Button(play_row, text="Nghe B [Phím B]", command=lambda: self._play("b"), state="disabled")
        self.btn_b.pack(side="left", fill="x", expand=True, padx=4, ipady=6)
        self.btn_x = ttk.Button(play_row, text="Nghe X [Phím X]", command=self._play_x, state="disabled")
        self.btn_x.pack(side="left", fill="x", expand=True, padx=4, ipady=6)
        self.btn_stop = ttk.Button(play_row, text="Dừng [Space]", command=self._stop, state="disabled")
        self.btn_stop.pack(side="left", fill="x", expand=True, padx=(4, 0), ipady=6)

        self.reveal_btn = ttk.Button(wrap, text="Hiện đáp án Blind A/B", command=self._reveal, state="disabled")
        self.reveal_btn.pack(fill="x", pady=(6, 8))

        abx_row = ttk.Frame(wrap)
        abx_row.pack(fill="x", pady=(2, 4))
        self.abx_start_btn = ttk.Button(abx_row, text="Bắt đầu ABX (10 lượt)", command=self._start_abx, state="disabled")
        self.abx_start_btn.pack(side="left")
        self.abx_guess_a = ttk.Button(abx_row, text="X là A", command=lambda: self._guess_abx("a"), state="disabled")
        self.abx_guess_a.pack(side="left", padx=(8, 4))
        self.abx_guess_b = ttk.Button(abx_row, text="X là B", command=lambda: self._guess_abx("b"), state="disabled")
        self.abx_guess_b.pack(side="left", padx=4)

        ttk.Label(wrap, textvariable=self.abx_var, style="Muted.TLabel", wraplength=640).pack(anchor="w", pady=(2, 4))
        ttk.Label(wrap, textvariable=self.status_var, style="Accent.TLabel", wraplength=640).pack(anchor="w", pady=(2, 0))

        self.bind("<a>", lambda _e: self.btn_a.invoke() if str(self.btn_a["state"]) == "normal" else None)
        self.bind("<b>", lambda _e: self.btn_b.invoke() if str(self.btn_b["state"]) == "normal" else None)
        self.bind("<x>", lambda _e: self.btn_x.invoke() if str(self.btn_x["state"]) == "normal" else None)
        self.bind("<space>", lambda _e: self._stop())
        self.protocol("WM_DELETE_WINDOW", self._on_close)

    def _pick(self, var: tk.StringVar) -> None:
        name = filedialog.askopenfilename(
            parent=self,
            filetypes=(("Audio", "*.flac *.wav *.mp3 *.m4a *.opus *.ogg *.aac *.aiff"), ("Tất cả tệp", "*.*")),
        )
        if name:
            var.set(name)

    def _prepare(self) -> None:
        pa = Path(self.var_a.get().strip())
        pb = Path(self.var_b.get().strip())
        if not pa.is_file() or not pb.is_file():
            messagebox.showerror("Thiếu tệp", "Hãy chọn đủ cả Bản A và Bản B hợp lệ.", parent=self)
            return
        try:
            ss = max(0.0, float(self.start_var.get().strip() or "0"))
            dur = max(2.0, min(60.0, float(self.dur_var.get().strip() or "20")))
        except ValueError:
            messagebox.showerror("Lỗi", "Giây bắt đầu / thời lượng phải là số.", parent=self)
            return

        self._stop()
        if self._player is not None:
            self._player.close()
            self._player = None
        self.prep_btn.configure(state="disabled")
        self.status_var.set("Đang cân bằng âm lượng 2 đoạn mẫu về -16 LUFS...")

        def _worker() -> None:
            try:
                td = Path(self._tmp_ctx.name)
                wa = _normalize_clip(pa, td / "clip_a.wav", start_sec=ss, dur_sec=dur)
                wb = _normalize_clip(pb, td / "clip_b.wav", start_sec=ss, dur_sec=dur)
                swapped = bool(self.blind_var.get()) and random.choice([False, True])
                ca, cb = (wb, wa) if swapped else (wa, wb)
                player: _WinMMSeamlessPlayer | _FFplayFallbackPlayer
                try:
                    player = _WinMMSeamlessPlayer(_load_wav_int16(ca), _load_wav_int16(cb))
                except Exception:
                    player = _FFplayFallbackPlayer(ca, cb, dur)

                def _done() -> None:
                    self._clip_a, self._clip_b = ca, cb
                    self._blind_swapped = swapped
                    self._player = player
                    d = player.duration_sec()
                    self.seek_scale.configure(to=max(1.0, d))
                    self.pos_var.set(0.0)
                    self.time_var.set(f"00:00 / 00:{int(round(d)):02d}")
                    self.prep_btn.configure(state="normal")
                    self.btn_a.configure(state="normal")
                    self.btn_b.configure(state="normal")
                    self.btn_stop.configure(state="normal")
                    self.abx_start_btn.configure(state="normal")
                    self.reveal_btn.configure(state="normal" if self.blind_var.get() else "disabled")
                    mode_txt = " (Blind: đã trộn A/B)" if self.blind_var.get() else ""
                    backend = "WinMM tức thì" if isinstance(player, _WinMMSeamlessPlayer) else "FFplay"
                    self.status_var.set(f"Sẵn sàng ({backend}{mode_txt})! Nhấn A / B để chuyển tức thì không khựng.")
                    self._schedule_tick()

                self.after(0, _done)
            except Exception as exc:
                err_msg = str(exc)

                def _fail() -> None:
                    self.prep_btn.configure(state="normal")
                    self.status_var.set("Chuẩn bị đoạn nghe thử thất bại.")
                    messagebox.showerror("Lỗi", err_msg, parent=self)

                self.after(0, _fail)

        threading.Thread(target=_worker, daemon=True).start()

    def _schedule_tick(self) -> None:
        if self._tick_job is not None:
            try:
                self.after_cancel(self._tick_job)
            except Exception:
                pass
        if self._player is not None:
            pos = self._player.position_sec()
            dur = self._player.duration_sec()
            self.pos_var.set(pos)
            self.time_var.set(f"00:{int(pos):02d} / 00:{int(dur):02d}")
        self._tick_job = self.after(120, self._schedule_tick)

    def _on_seek(self, val: str) -> None:
        if self._player is not None:
            try:
                self._player.seek(float(val))
            except Exception:
                pass

    def _stop(self) -> None:
        if self._player is not None:
            self._player.stop()

    def _play(self, slot: str) -> None:
        if self._player is None:
            return
        self._player.play(slot)
        lbl = "Bản A" if slot == "a" else "Bản B"
        self.status_var.set(f"Đang phát {lbl} (-16 LUFS) — chuyển A/B tức thì tại cùng mốc thời gian.")

    def _play_x(self) -> None:
        if self._player is None or not self._abx_active:
            return
        self._player.play(self._abx_target)
        self.status_var.set(f"Đang phát X (Lượt {self._abx_trial}/{self._abx_total})...")

    def _start_abx(self) -> None:
        if self._player is None:
            return
        self._abx_active = True
        self._abx_trial = 1
        self._abx_correct = 0
        self._abx_target = random.choice(["a", "b"])
        self.btn_x.configure(state="normal")
        self.abx_guess_a.configure(state="normal")
        self.abx_guess_b.configure(state="normal")
        self.abx_var.set(f"ABX Lượt 1/{self._abx_total}: Nghe [A], [B], [X] rồi chọn X là A hay X là B.")
        self._play_x()

    def _guess_abx(self, choice: str) -> None:
        if not self._abx_active:
            return
        if choice == self._abx_target:
            self._abx_correct += 1
        if self._abx_trial >= self._abx_total:
            self._abx_active = False
            self.btn_x.configure(state="disabled")
            self.abx_guess_a.configure(state="disabled")
            self.abx_guess_b.configure(state="disabled")
            pval = abx_p_value(self._abx_correct, self._abx_total)
            verdict = "Phân biệt rõ ràng (p < 0.05)" if pval < 0.05 else "Chưa đủ khác biệt có ý nghĩa thống kê (p >= 0.05)"
            res = f"Kết quả ABX: Đúng {self._abx_correct}/{self._abx_total} | p = {pval:.4f} — {verdict}"
            self.abx_var.set(res)
            messagebox.showinfo("Kết quả ABX 10 lượt", res, parent=self)
            return
        self._abx_trial += 1
        self._abx_target = random.choice(["a", "b"])
        self.abx_var.set(
            f"ABX Lượt {self._abx_trial}/{self._abx_total} (tạm đúng {self._abx_correct}/{self._abx_trial - 1}): "
            "Nghe [A], [B], [X] rồi chọn đáp án."
        )
        self._play_x()

    def _reveal(self) -> None:
        if self._blind_swapped:
            msg = "Đáp án: Nút A = Bản B (Sau AI)  |  Nút B = Bản A (Gốc)"
        else:
            msg = "Đáp án: Nút A = Bản A (Gốc)  |  Nút B = Bản B (Sau AI)"
        self.status_var.set(msg)
        messagebox.showinfo("Kết quả Blind Test", msg, parent=self)

    def _on_close(self) -> None:
        if self._tick_job is not None:
            try:
                self.after_cancel(self._tick_job)
            except Exception:
                pass
            self._tick_job = None
        if self._player is not None:
            self._player.close()
            self._player = None
        self._tmp_ctx.cleanup()
        self.destroy()


def open_ab_window(master: tk.Misc, path_a: Path) -> ABPlayerWindow:
    """Open the loudness-matched A/B & ABX preview window."""
    return ABPlayerWindow(master, path_a)
