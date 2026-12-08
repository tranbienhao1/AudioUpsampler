from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import threading
import numpy as np
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

# Requires FFmpeg installed and available on PATH.
WARNING = "FLAC khong the khoi phuc chi tiet da mat trong MP3." 


def convert_file(source: Path, output_dir: Path | None = None, sample_rate: int | None = None, overwrite: bool = False) -> Path:
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise RuntimeError("Khong tim thay FFmpeg. Cai FFmpeg va them ffmpeg.exe vao PATH.")
    source = source.expanduser().resolve()
    if not source.is_file():
        raise FileNotFoundError(f"Khong tim thay tep: {source}")
    if source.suffix.lower() != ".mp3":
        raise ValueError("Dau vao phai la tep .mp3")
    if sample_rate is not None and not 8000 <= sample_rate <= 384000:
        raise ValueError("Sample rate phai tu 8000 den 384000 Hz")
    folder = output_dir.expanduser().resolve() if output_dir else source.parent
    folder.mkdir(parents=True, exist_ok=True)
    destination = folder / f"{source.stem}.flac"
    if destination.resolve() == source:
        raise ValueError("Tep dau ra trung tep dau vao")
    if destination.exists() and not overwrite:
        raise FileExistsError(f"Tep da ton tai: {destination}")
    command = [ffmpeg, "-hide_banner", "-nostdin", "-y" if overwrite else "-n", "-i", str(source), "-map", "0:a:0", "-vn"]
    if sample_rate:
        command += ["-ar", str(sample_rate)]
    command += ["-c:a", "flac", str(destination)]
    result = subprocess.run(command, capture_output=True, text=True, encoding="utf-8", errors="replace")
    if result.returncode:
        destination.unlink(missing_ok=True)
        raise RuntimeError(result.stderr.strip() or "FFmpeg chuyen doi that bai")
    return destination


WARNING = "Lưu ý: FLAC là định dạng lossless, nhưng chuyển từ MP3 không khôi phục được âm thanh đã mất khi nén."


def convert_file(source: Path, output_dir: Path | None = None, sample_rate: int | None = None) -> Path:
    """Convert MP3 to FLAC using FFmpeg. Resampling does not improve source quality."""
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise RuntimeError("Không tìm thấy FFmpeg. Cài FFmpeg và thêm ffmpeg.exe vào PATH trước khi chạy.")
    source = source.expanduser().resolve()
    if not source.is_file():
        raise FileNotFoundError(f"Không tìm thấy tệp: {source}")
    if source.suffix.lower() != ".mp3":
        raise ValueError("Đầu vào phải là tệp .mp3")
    destination_dir = output_dir.expanduser().resolve() if output_dir else source.parent
    destination_dir.mkdir(parents=True, exist_ok=True)
    destination = destination_dir / f"{source.stem}.flac"
    if destination == source:
        raise ValueError("Tệp đầu ra trùng với tệp đầu vào")

    command = [ffmpeg, "-hide_banner", "-nostdin", "-y", "-i", str(source), "-map", "0:a:0", "-vn"]
    if sample_rate is not None:
        if not 8000 <= sample_rate <= 384000:
            raise ValueError("Tần số lấy mẫu phải từ 8000 đến 384000 Hz")
        command += ["-ar", str(sample_rate)]
    command += ["-c:a", "flac", str(destination)]
    result = subprocess.run(command, capture_output=True, text=True, encoding="utf-8", errors="replace")
    if result.returncode:
        destination.unlink(missing_ok=True)
        raise RuntimeError(result.stderr.strip() or "FFmpeg chuyển đổi thất bại")
    return destination


def main() -> int:
    parser = argparse.ArgumentParser(description="Chuyển MP3 sang FLAC bằng FFmpeg.")
    parser.add_argument("input", nargs="?", help="Tệp MP3 đầu vào")
    parser.add_argument("-o", "--output-dir", type=Path, help="Thư mục lưu FLAC (mặc định cùng thư mục MP3)")
    parser.add_argument("--sample-rate", type=int, help="Tùy chọn đổi tần số lấy mẫu, ví dụ 96000; không tăng chất lượng nguồn")
    args = parser.parse_args()
    print(WARNING)
    try:
        source = Path(args.input) if args.input else Path(input("Đường dẫn MP3: ").strip().strip('"'))
        print(f"Đã lưu: {convert_file(source, args.output_dir, args.sample_rate)}")
        return 0
    except (RuntimeError, FileNotFoundError, ValueError, OSError) as exc:
        print(f"Lỗi: {exc}", file=sys.stderr)
        return 1


class App(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("MP3 sang FLAC")
        self.geometry("650x430")
        self.files = []
        self.output = tk.StringVar()
        self.rate = tk.StringVar(value="Nguon (mac dinh)")
        self.overwrite = tk.BooleanVar(value=False)
        self.status = tk.StringVar(value=WARNING)
        frame = ttk.Frame(self, padding=14)
        frame.pack(fill="both", expand=True)
        ttk.Label(frame, text="MP3 → FLAC", font=("Segoe UI", 18, "bold")).pack(anchor="w")
        ttk.Button(frame, text="Them MP3...", command=self.add).pack(anchor="w", pady=8)
        self.listbox = tk.Listbox(frame, height=10, selectmode=tk.EXTENDED)
        self.listbox.pack(fill="both", expand=True)
        row = ttk.Frame(frame); row.pack(fill="x", pady=8)
        ttk.Label(row, text="Thu muc dau ra:").pack(side="left")
        ttk.Entry(row, textvariable=self.output).pack(side="left", fill="x", expand=True, padx=8)
        ttk.Button(row, text="Chon...", command=self.browse).pack(side="right")
        row = ttk.Frame(frame); row.pack(fill="x")
        ttk.Label(row, text="Sample rate:").pack(side="left")
        ttk.Combobox(row, textvariable=self.rate, state="readonly", values=("Nguon (mac dinh)", "44100 Hz", "48000 Hz", "96000 Hz", "192000 Hz"), width=20).pack(side="left", padx=8)
        ttk.Checkbutton(row, text="Ghi de tep da co", variable=self.overwrite).pack(side="left")
        self.bar = ttk.Progressbar(frame, mode="determinate"); self.bar.pack(fill="x", pady=(10, 4))
        ttk.Button(frame, text="Chuyen doi", command=self.start).pack(anchor="e")
        ttk.Label(frame, textvariable=self.status).pack(anchor="w", pady=6)

    def add(self):
        for name in filedialog.askopenfilenames(filetypes=(("MP3", "*.mp3"), ("Tat ca tep", "*.*"))):
            p = Path(name)
            if p not in self.files:
                self.files.append(p); self.listbox.insert("end", str(p))

    def browse(self):
        folder = filedialog.askdirectory()
        if folder: self.output.set(folder)

    def start(self):
        if not self.files:
            messagebox.showinfo("Thong tin", "Hay chon tep MP3 truoc."); return
        rate = None if self.rate.get().startswith("Nguon") else int(self.rate.get().split()[0])
        folder = Path(self.output.get()) if self.output.get().strip() else None
        self.bar.configure(maximum=len(self.files), value=0)
        threading.Thread(target=self.worker, args=(list(self.files), folder, rate, self.overwrite.get()), daemon=True).start()

    def worker(self, files, folder, rate, overwrite):
        done, errors = [], []
        for i, source in enumerate(files, 1):
            try: done.append(str(convert_file(source, folder, rate, overwrite)))
            except Exception as exc: errors.append(f"{source.name}: {exc}")
            self.after(0, lambda n=i: self.bar.configure(value=n))
        report = "\n".join(done[:8])
        if errors: report += "\n\nLoi:\n" + "\n".join(errors[:8])
        self.after(0, lambda: self.status.set(f"Hoan tat: {len(done)}/{len(files)} tep; loi: {len(errors)}"))
        self.after(0, lambda: messagebox.showinfo("Ket qua", report or "Khong co tep nao duoc chuyen."))


def main() -> int:
    parser = argparse.ArgumentParser(description="Chuyen MP3 sang FLAC bang FFmpeg")
    parser.add_argument("input", nargs="*", help="Mot hoac nhieu tep MP3")
    parser.add_argument("-o", "--output-dir", type=Path)
    parser.add_argument("--sample-rate", type=int)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--gui", action="store_true")
    args = parser.parse_args()
    if args.gui or not args.input:
        App().mainloop(); return 0
    failed = False
    for item in args.input:
        try: print(f"OK: {convert_file(Path(item), args.output_dir, args.sample_rate, args.overwrite)}")
        except (RuntimeError, FileNotFoundError, FileExistsError, ValueError, OSError) as exc:
            failed = True; print(f"LOI [{item}]: {exc}", file=sys.stderr)
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
