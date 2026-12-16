"""Built-in Dark-Mode Audio Spectrum Analyzer & A/B Comparator (Tkinter + NumPy + FFmpeg)."""

from __future__ import annotations

import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import threading
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
from typing import Any

import numpy as np

_ROOT_DIR = Path(__file__).resolve().parent.parent
if str(_ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(_ROOT_DIR))

_SUBPROCESS_FLAGS = getattr(subprocess, "CREATE_NO_WINDOW", 0) if os.name == "nt" else 0


def _guess_sibling_output(src: Path) -> Path | None:
    """Look for a likely upsampled sibling next to src (e.g. *_auto*.flac)."""
    for pat in (f"{src.stem}_auto*.flac", f"{src.stem}_*.flac", f"{src.stem}_*.m4a", f"{src.stem}*.wav"):
        for cand in sorted(src.parent.glob(pat)):
            if cand.resolve() != src.resolve():
                return cand
    return None


def compute_spectrum(path: Path, n_fft: int = 8192) -> dict[str, Any]:
    """Compute averaged dBFS spectrum via FFmpeg + NumPy."""
    ffmpeg = shutil.which("ffmpeg")
    ffprobe = shutil.which("ffprobe")
    if not ffmpeg or not ffprobe:
        raise RuntimeError("Cần cài FFmpeg và ffprobe trong PATH.")

    probe = subprocess.run(
        [
            ffprobe, "-v", "error", "-select_streams", "a:0",
            "-show_entries", "stream=sample_rate,channels,codec_name:format=duration",
            "-of", "default=noprint_wrappers=1", str(path),
        ],
        capture_output=True,
        text=True,
        creationflags=_SUBPROCESS_FLAGS,
    )
    sr = 48000
    dur = 0.0
    codec = "unknown"
    for line in (probe.stdout or "").splitlines():
        if line.startswith("sample_rate="):
            try:
                sr = max(8000, int(line.split("=", 1)[1].strip()))
            except ValueError:
                pass
        elif line.startswith("duration="):
            try:
                dur = max(0.0, float(line.split("=", 1)[1].strip()))
            except ValueError:
                pass
        elif line.startswith("codec_name="):
            codec = line.split("=", 1)[1].strip()

    if dur > 65.0:
        offsets = [max(0.0, dur * f - 10.0) for f in (0.20, 0.50, 0.80)]
        chunks = []
        for ss in offsets:
            p = subprocess.run(
                [
                    ffmpeg, "-hide_banner", "-nostdin", "-v", "error",
                    "-ss", f"{ss:.2f}", "-t", "20", "-i", str(path),
                    "-map", "0:a:0", "-vn", "-ac", "1", "-ar", str(sr),
                    "-f", "f32le", "pipe:1",
                ],
                capture_output=True,
                creationflags=_SUBPROCESS_FLAGS,
            )
            if p.stdout:
                chunks.append(np.frombuffer(p.stdout, dtype=np.float32))
        pcm = np.concatenate(chunks) if chunks else np.zeros(n_fft, dtype=np.float32)
    else:
        p = subprocess.run(
            [
                ffmpeg, "-hide_banner", "-nostdin", "-v", "error",
                "-i", str(path), "-map", "0:a:0", "-vn",
                "-ac", "1", "-ar", str(sr), "-f", "f32le", "pipe:1",
            ],
            capture_output=True,
            creationflags=_SUBPROCESS_FLAGS,
        )
        pcm = np.frombuffer(p.stdout, dtype=np.float32) if p.stdout else np.zeros(n_fft, dtype=np.float32)

    if len(pcm) < n_fft:
        pcm = np.pad(pcm, (0, n_fft - len(pcm)))

    hop = n_fft // 2
    n_frames = max(1, (len(pcm) - n_fft) // hop + 1)
    win = np.hanning(n_fft).astype(np.float32)
    scale = float(np.sum(win) ** 2) * 0.25

    psd_sum = np.zeros(n_fft // 2 + 1, dtype=np.float64)
    peak_max = np.zeros(n_fft // 2 + 1, dtype=np.float64)
    n_rows_2d = 256
    n_bins = n_fft // 2 + 1
    row_edges = np.linspace(0, n_bins, n_rows_2d + 1, dtype=int)
    col_stride = max(1, n_frames // 480)
    spec_cols: list[Any] = []

    for start_f in range(0, n_frames, 256):
        end_f = min(n_frames, start_f + 256)
        idx = np.arange(n_fft)[None, :] + (np.arange(start_f, end_f) * hop)[:, None]
        frames = pcm[idx] * win[None, :]
        mag2 = np.abs(np.fft.rfft(frames, axis=1)) ** 2
        psd_sum += np.sum(mag2, axis=0)
        peak_max = np.maximum(peak_max, np.max(mag2, axis=0))

        sub = mag2[::col_stride]
        if len(sub):
            col_mat = np.empty((len(sub), n_rows_2d), dtype=np.float32)
            for r_i in range(n_rows_2d):
                b0, b1 = row_edges[r_i], max(row_edges[r_i] + 1, row_edges[r_i + 1])
                col_mat[:, r_i] = 10.0 * np.log10(np.maximum(np.mean(sub[:, b0:b1], axis=1) / scale, 1e-13))
            spec_cols.append(col_mat)

    spec_2d = np.concatenate(spec_cols, axis=0).T if spec_cols else np.full((n_rows_2d, 1), -120.0, dtype=np.float32)
    psd_db = 10.0 * np.log10(np.maximum(psd_sum / (n_frames * scale), 1e-13))
    peak_db = 10.0 * np.log10(np.maximum(peak_max / scale, 1e-13))
    freqs = np.fft.rfftfreq(n_fft, 1.0 / sr)

    nyq = sr / 2.0
    above = freqs[psd_db > -95.0]
    reaches_khz = float(above[-1] / 1000.0) if len(above) else 0.0

    sharp_cliff = False
    for f0 in range(15000, min(int(nyq) - 1000, 21000), 500):
        m_lo = (freqs >= f0 - 1500) & (freqs < f0 - 500)
        m_hi = (freqs >= f0 + 500) & (freqs < f0 + 1500)
        if np.any(m_lo) and np.any(m_hi):
            if float(np.mean(psd_db[m_lo]) - np.mean(psd_db[m_hi])) >= 18.0:
                sharp_cliff = True
                break

    return {
        "name": path.name,
        "sr": sr,
        "nyq": nyq,
        "duration": dur,
        "codec": codec,
        "freqs": freqs,
        "db": psd_db,
        "peak_db": peak_db,
        "spec_2d": spec_2d,
        "reaches_khz": reaches_khz,
        "sharp_cliff": sharp_cliff,
    }


_MAGMA_STOPS = np.array(
    [
        [0, 0, 4],
        [59, 15, 112],
        [140, 41, 129],
        [222, 73, 104],
        [254, 159, 109],
        [252, 253, 191],
    ],
    dtype=np.float32,
)


def _render_magma_ppm(spec_2d: np.ndarray, out_w: int, out_h: int) -> bytes:
    """Render 2D dBFS spectrogram (rows=freq, cols=time) as binary PPM P6 using Magma LUT."""
    out_w = max(16, int(out_w))
    out_h = max(16, int(out_h))
    src_h, src_w = spec_2d.shape
    y_idx = np.linspace(src_h - 1, 0, out_h).astype(np.int32)
    x_idx = np.linspace(0, max(0, src_w - 1), out_w).astype(np.int32)
    grid = spec_2d[np.ix_(y_idx, x_idx)]
    t = np.clip((grid + 110.0) / 95.0, 0.0, 1.0) * (len(_MAGMA_STOPS) - 1)
    i0 = np.clip(np.floor(t).astype(np.int32), 0, len(_MAGMA_STOPS) - 2)
    frac = (t - i0)[..., None]
    rgb = np.clip(_MAGMA_STOPS[i0] * (1.0 - frac) + _MAGMA_STOPS[i0 + 1] * frac, 0, 255).astype(np.uint8)
    hdr = f"P6 {out_w} {out_h} 255\n".encode("ascii")
    return hdr + rgb.tobytes()


class SpectrumWindow(tk.Toplevel):
    """Dark-mode interactive log-frequency spectrum viewer with A/B overlay."""

    _BG = "#121318"
    _PANEL = "#1a1c24"
    _GRID = "#262936"
    _TEXT = "#d8dce8"
    _MUTED = "#8a90a6"
    _COLOR_A = "#f59e0b"
    _COLOR_A_PEAK = "#92400e"
    _COLOR_B = "#38bdf8"
    _COLOR_B_PEAK = "#075985"

    def __init__(self, master: tk.Misc, path_a: Path) -> None:
        super().__init__(master)
        self.title(f"Soi phổ âm thanh — {path_a.name}")
        self.geometry("960x560")
        self.minsize(760, 440)
        self.configure(bg=self._BG)
        try:
            from ui.theme import set_win32_titlebar_dark

            set_win32_titlebar_dark(self, True)
        except Exception:
            pass

        self._spec_a: dict[str, Any] | None = None
        self._spec_b: dict[str, Any] | None = None
        self._spec_photo: tk.PhotoImage | None = None
        self._plot_bounds: tuple[int, int, int, int, float, float, float, float] | None = None

        top = tk.Frame(self, bg=self._PANEL, padx=12, pady=8)
        top.pack(fill="x")
        self._info_var = tk.StringVar(value=f"Đang phân tích phổ {path_a.name}...")
        tk.Label(
            top, textvariable=self._info_var, bg=self._PANEL, fg=self._TEXT,
            font=("Segoe UI", 10, "bold"), anchor="w",
        ).pack(side="left", fill="x", expand=True)

        self._view_var = tk.StringVar(value="Đường phổ (SPAN)")
        view_cb = ttk.Combobox(
            top, textvariable=self._view_var, state="readonly",
            values=("Đường phổ (SPAN)", "Spectrogram (Spek)"), width=17,
        )
        view_cb.pack(side="right", padx=(6, 0))
        view_cb.bind("<<ComboboxSelected>>", lambda _e: self._redraw())

        self._slope_var = tk.StringVar(value="0 dB/oct")
        slope_cb = ttk.Combobox(
            top, textvariable=self._slope_var, state="readonly",
            values=("0 dB/oct", "+3 dB/oct", "+4.5 dB/oct"), width=11,
        )
        slope_cb.pack(side="right", padx=(6, 0))
        slope_cb.bind("<<ComboboxSelected>>", lambda _e: self._redraw())

        self._peak_var = tk.BooleanVar(value=True)
        ttk.Checkbutton(top, text="Peak Hold", variable=self._peak_var, command=self._redraw).pack(side="right", padx=(6, 4))

        ttk.Button(top, text="Lưu ảnh PNG...", command=self._export_png).pack(side="right", padx=(6, 0))
        ttk.Button(top, text="So sánh File B...", command=self._load_b).pack(side="right", padx=(6, 0))
        ttk.Button(top, text="Xóa File B", command=self._clear_b).pack(side="right", padx=(6, 0))

        self._canvas = tk.Canvas(self, bg=self._BG, highlightthickness=0)
        self._canvas.pack(fill="both", expand=True, padx=10, pady=10)
        self._canvas.bind("<Configure>", lambda _e: self._redraw())
        self._canvas.bind("<Motion>", self._on_mouse_move)
        self._canvas.bind("<Leave>", lambda _e: self._canvas.delete("crosshair"))

        self._load_file(path_a, slot="a")
        sibling = _guess_sibling_output(path_a)
        if sibling is not None:
            self._load_file(sibling, slot="b")

    def _export_png(self) -> None:
        if self._spec_a is None:
            messagebox.showinfo("Lưu ảnh phổ", "Chưa có dữ liệu phổ để xuất.", parent=self)
            return
        ffmpeg = shutil.which("ffmpeg")
        if not ffmpeg:
            messagebox.showerror("Thiếu FFmpeg", "Cần FFmpeg trong PATH để xuất ảnh PNG.", parent=self)
            return
        default_name = f"{Path(str(self._spec_a['name'])).stem}_spectrum.png"
        out_path = filedialog.asksaveasfilename(
            parent=self,
            title="Lưu ảnh biểu đồ phổ",
            initialfile=default_name,
            defaultextension=".png",
            filetypes=(("PNG Image", "*.png"),),
        )
        if not out_path:
            return
        spec = self._spec_b if (self._view_var.get().startswith("Spectrogram") and self._spec_b is not None) else self._spec_a
        assert spec is not None
        if self._view_var.get().startswith("Spectrogram") and "spectrogram" in spec:
            ppm_bytes = _render_magma_ppm(spec["spectrogram"], 1200, 640)
        else:
            w, h = 1200, 640
            img = np.full((h, w, 3), [18, 19, 24], dtype=np.uint8)
            img[40 : h - 50, 70 : w - 30] = [26, 28, 36]
            slope_txt = self._slope_var.get()
            slope = 4.5 if "4.5" in slope_txt else (3.0 if "3" in slope_txt else 0.0)
            for s_obj, col in ((self._spec_a, (245, 158, 11)), (self._spec_b, (56, 189, 248))):
                if s_obj is None:
                    continue
                freqs = s_obj["freqs"]
                vals = s_obj["avg_db"] + slope * np.log2(np.maximum(freqs, 20.0) / 1000.0)
                mask = freqs >= 20.0
                f_m, v_m = freqs[mask], vals[mask]
                xs = np.clip(70 + ((np.log10(f_m) - math.log10(20.0)) / (math.log10(24000.0) - math.log10(20.0))) * (w - 100), 70, w - 31).astype(np.int32)
                ys = np.clip(40 + ((0.0 - v_m) / 110.0) * (h - 90), 40, h - 51).astype(np.int32)
                for px, py in zip(xs, ys):
                    img[max(40, py - 1) : min(h - 50, py + 2), px] = col
            ppm_bytes = f"P6\n{w} {h}\n255\n".encode("ascii") + img.tobytes()

        res = subprocess.run(
            [ffmpeg, "-hide_banner", "-nostdin", "-y", "-v", "error", "-f", "image2pipe", "-vcodec", "ppm", "-i", "pipe:0", str(out_path)],
            input=ppm_bytes,
            capture_output=True,
            creationflags=_SUBPROCESS_FLAGS,
        )
        if res.returncode == 0 and Path(out_path).is_file():
            self._info_var.set(f"Đã lưu ảnh phổ: {Path(out_path).name}")
        else:
            messagebox.showerror("Lỗi lưu PNG", (res.stderr or b"").decode("utf-8", errors="replace"), parent=self)

    def _load_b(self) -> None:
        name = filedialog.askopenfilename(
            parent=self,
            title="Chọn tệp B để so sánh phổ (Trước / Sau)",
            filetypes=(("Audio", "*.flac *.wav *.mp3 *.m4a *.opus *.ogg *.aac *.aiff"), ("Tất cả tệp", "*.*")),
        )
        if name:
            self._load_file(Path(name), slot="b")

    def _clear_b(self) -> None:
        self._spec_b = None
        self._update_header()
        self._redraw()

    def _load_file(self, path: Path, slot: str) -> None:
        self._info_var.set(f"Đang phân tích phổ {path.name}...")

        def _worker() -> None:
            try:
                spec = compute_spectrum(path)

                def _apply() -> None:
                    if slot == "a":
                        self._spec_a = spec
                    else:
                        self._spec_b = spec
                    self._update_header()
                    self._redraw()

                self.after(0, _apply)
            except Exception as exc:
                err_msg = str(exc)
                self.after(0, lambda m=err_msg: messagebox.showerror("Lỗi soi phổ", m, parent=self))

        threading.Thread(target=_worker, daemon=True).start()

    def _update_header(self) -> None:
        parts = []
        if self._spec_a:
            a = self._spec_a
            tag = "Cắt gắt" if a["sharp_cliff"] else "Mượt"
            parts.append(f"[A] {a['name']} ({a['sr']/1000:.1f} kHz · đạt {a['reaches_khz']:.1f} kHz · {tag})")
        if self._spec_b:
            b = self._spec_b
            tag = "Cắt gắt" if b["sharp_cliff"] else "Mượt"
            parts.append(f"[B] {b['name']} ({b['sr']/1000:.1f} kHz · đạt {b['reaches_khz']:.1f} kHz · {tag})")
        self._info_var.set("   |   ".join(parts) if parts else "Chưa có dữ liệu phổ.")

    def _redraw(self) -> None:
        c = self._canvas
        c.delete("all")
        w = max(200, c.winfo_width())
        h = max(160, c.winfo_height())
        pad_l, pad_r, pad_t, pad_b = 58, 24, 24, 38
        plot_w = w - pad_l - pad_r
        plot_h = h - pad_t - pad_b
        if plot_w < 50 or plot_h < 50:
            return

        f_min = 20.0
        max_nyq = 24000.0
        for sp in (self._spec_a, self._spec_b):
            if sp and sp["nyq"] > max_nyq:
                max_nyq = float(sp["nyq"])
        log_min = math.log10(f_min)
        log_max = math.log10(max_nyq)
        db_top, db_bot = -10.0, -120.0
        self._plot_bounds = (pad_l, pad_r, pad_t, pad_b, f_min, max_nyq, db_top, db_bot)

        if self._view_var.get().startswith("Spectrogram") and self._spec_a and "spec_2d" in self._spec_a:
            ppm = _render_magma_ppm(self._spec_a["spec_2d"], plot_w, plot_h)
            self._spec_photo = tk.PhotoImage(data=ppm)
            c.create_image(pad_l, pad_t, image=self._spec_photo, anchor="nw")
            for f_hz in range(0, int(max_nyq) + 1, 4000):
                y = pad_t + plot_h * (1.0 - f_hz / max_nyq)
                is_ref = f_hz in (16000, 20000)
                c.create_line(
                    pad_l, y, w - pad_r, y,
                    fill="#ef4444" if is_ref else "#383d52",
                    dash=(3, 3) if is_ref else (2, 4),
                )
                c.create_text(pad_l - 8, y, text=f"{f_hz // 1000}k", fill="#fca5a5" if is_ref else self._MUTED, anchor="e", font=("Segoe UI", 8))
            c.create_rectangle(pad_l, pad_t, w - pad_r, h - pad_b, outline="#4b5563")
            c.create_text(w - pad_r - 8, pad_t + 12, text=f"Spek Heatmap — {self._spec_a['name']}", fill="#f8fafc", anchor="e", font=("Segoe UI", 9, "bold"))
            return

        def fx(freq: float) -> float:
            f = max(f_min, min(max_nyq, freq))
            return pad_l + (math.log10(f) - log_min) / (log_max - log_min) * plot_w

        def fy(db: float) -> float:
            d = max(db_bot, min(db_top, db))
            return pad_t + (db_top - d) / (db_top - db_bot) * plot_h

        for db in (-20, -40, -60, -80, -100, -120):
            y = fy(db)
            c.create_line(pad_l, y, w - pad_r, y, fill=self._GRID)
            c.create_text(pad_l - 8, y, text=f"{db}", fill=self._MUTED, anchor="e", font=("Segoe UI", 8))

        ticks = [20, 50, 100, 200, 500, 1000, 2000, 5000, 10000, 16000, 20000, 22000]
        if max_nyq > 25000:
            ticks.extend([30000, 44000])
        for f in ticks:
            if f > max_nyq:
                continue
            x = fx(f)
            is_ref = f in (20000, 22000)
            c.create_line(
                x, pad_t, x, h - pad_b,
                fill="#7f1d1d" if is_ref else self._GRID,
                dash=(3, 3) if is_ref else (),
            )
            lbl = f"{f // 1000}k" if f >= 1000 else str(f)
            c.create_text(x, h - pad_b + 14, text=lbl, fill="#fca5a5" if is_ref else self._MUTED, font=("Segoe UI", 8))

        c.create_rectangle(pad_l, pad_t, w - pad_r, h - pad_b, outline="#383d52")
        c.create_text(14, pad_t + plot_h / 2, text="dBFS", fill=self._MUTED, angle=90, font=("Segoe UI", 8))

        slope_str = self._slope_var.get()
        slope_db = 4.5 if "+4.5" in slope_str else (3.0 if "+3" in slope_str else 0.0)
        show_peak = bool(self._peak_var.get())
        self._plot_bounds = (pad_l, pad_r, pad_t, pad_b, f_min, max_nyq, db_top, db_bot)

        def _draw_curve(freqs_arr: Any, vals_arr: Any, color: str, width: float) -> None:
            mask = freqs_arr >= f_min
            f_arr = freqs_arr[mask]
            d_arr = vals_arr[mask]
            if slope_db > 0.0:
                d_arr = d_arr + slope_db * np.log2(np.maximum(f_arr, f_min) / 1000.0)
            if len(f_arr) < 2:
                return
            xs = pad_l + (np.log10(np.clip(f_arr, f_min, max_nyq)) - log_min) / (log_max - log_min) * plot_w
            pts: list[float] = []
            bins = int(plot_w)
            edges = np.linspace(pad_l, pad_l + plot_w, bins + 1)
            bin_idx = np.clip(np.searchsorted(edges, xs) - 1, 0, bins - 1)
            for b_i in range(bins):
                sel = d_arr[bin_idx == b_i]
                if len(sel):
                    pts.extend([pad_l + b_i + 0.5, fy(float(np.max(sel)))])
            if len(pts) >= 4:
                c.create_line(*pts, fill=color, width=width, smooth=False)

        if show_peak:
            for spec, pcol in ((self._spec_b, self._COLOR_B_PEAK), (self._spec_a, self._COLOR_A_PEAK)):
                if spec and "peak_db" in spec:
                    _draw_curve(spec["freqs"], spec["peak_db"], pcol, 1.0)

        for spec, color in ((self._spec_b, self._COLOR_B), (self._spec_a, self._COLOR_A)):
            if spec:
                _draw_curve(spec["freqs"], spec["db"], color, 1.6)

        lx = w - pad_r - 10
        ly = pad_t + 12
        if self._spec_a:
            c.create_text(lx, ly, text=f"━ File A ({self._spec_a['reaches_khz']:.1f} kHz)", fill=self._COLOR_A, anchor="e", font=("Segoe UI", 9, "bold"))
            ly += 18
        if self._spec_b:
            c.create_text(lx, ly, text=f"━ File B ({self._spec_b['reaches_khz']:.1f} kHz)", fill=self._COLOR_B, anchor="e", font=("Segoe UI", 9, "bold"))

    def _on_mouse_move(self, event: tk.Event[Any]) -> None:
        c = self._canvas
        c.delete("crosshair")
        if not self._plot_bounds or not self._spec_a:
            return
        pad_l, pad_r, pad_t, pad_b, f_min, max_nyq, db_top, db_bot = self._plot_bounds
        w, h = c.winfo_width(), c.winfo_height()
        if not (pad_l <= event.x <= w - pad_r and pad_t <= event.y <= h - pad_b):
            return
        plot_w = max(1, w - pad_l - pad_r)
        plot_h = max(1, h - pad_t - pad_b)
        c.create_line(event.x, pad_t, event.x, h - pad_b, fill="#9ca3af", dash=(2, 2), tags="crosshair")
        c.create_line(pad_l, event.y, w - pad_r, event.y, fill="#9ca3af", dash=(2, 2), tags="crosshair")

        if self._view_var.get().startswith("Spectrogram"):
            freq = max(0.0, min(max_nyq, max_nyq * (1.0 - (event.y - pad_t) / plot_h)))
            pct_t = 100.0 * (event.x - pad_l) / plot_w
            f_txt = f"{freq / 1000.0:.2f} kHz" if freq >= 1000.0 else f"{freq:.0f} Hz"
            readout = f"{f_txt}  |  Vị trí: {pct_t:.0f}%"
            c.create_text(pad_l + 10, pad_t + 12, text=readout, fill="#f8fafc", anchor="w", font=("Segoe UI", 9, "bold"), tags="crosshair")
            return

        frac = (event.x - pad_l) / plot_w
        freq = 10.0 ** (math.log10(f_min) + frac * (math.log10(max_nyq) - math.log10(f_min)))
        slope_str = self._slope_var.get()
        slope_db = 4.5 if "+4.5" in slope_str else (3.0 if "+3" in slope_str else 0.0)
        tilt = slope_db * math.log2(max(freq, f_min) / 1000.0) if slope_db > 0.0 else 0.0

        f_txt = f"{freq / 1000.0:.2f} kHz" if freq >= 1000.0 else f"{freq:.0f} Hz"
        a_db = float(np.interp(freq, self._spec_a["freqs"], self._spec_a["db"])) + tilt
        readout = f"{f_txt}  |  A: {a_db:.1f} dB"
        if self._spec_b:
            b_db = float(np.interp(freq, self._spec_b["freqs"], self._spec_b["db"])) + tilt
            readout += f"  |  B: {b_db:.1f} dB"
        c.create_text(pad_l + 10, pad_t + 12, text=readout, fill="#e5e7eb", anchor="w", font=("Segoe UI", 9, "bold"), tags="crosshair")


def open_spectrum_window(master: tk.Misc, path_a: Path) -> SpectrumWindow:
    """Open the interactive spectrum analyzer window for path_a."""
    return SpectrumWindow(master, path_a)
