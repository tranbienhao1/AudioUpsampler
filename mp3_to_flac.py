"""Reliable MP3 to FLAC conversion.

The project has a larger AI upsampler in :mod:`upsample`, while this module is
the small, dependency-free converter that is useful for a quick lossless
container conversion. FFmpeg is still required, but output files are written
through a temporary file so a failed conversion cannot leave a corrupt FLAC
with the final name.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
from typing import Callable, Iterable, Sequence


WARNING = (
    "Lưu ý: FLAC là định dạng lossless, nhưng chuyển từ MP3 không khôi phục "
    "được âm thanh đã mất khi nén."
)
SUPPORTED_EXTENSIONS = {".mp3"}


@dataclass(frozen=True)
class ConversionResult:
    """Outcome of one conversion in a batch."""

    source: Path
    destination: Path | None
    error: str = ""

    @property
    def ok(self) -> bool:
        return self.destination is not None and not self.error

    def as_json(self) -> dict[str, object]:
        data = asdict(self)
        data["source"] = str(self.source)
        data["destination"] = str(self.destination) if self.destination else None
        data["ok"] = self.ok
        return data


def _ffmpeg_path() -> str:
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise RuntimeError(
            "Không tìm thấy FFmpeg. Cài FFmpeg và thêm ffmpeg.exe vào PATH trước khi chạy."
        )
    return ffmpeg


def _validate_sample_rate(sample_rate: int | None) -> None:
    if sample_rate is not None and not 8_000 <= sample_rate <= 384_000:
        raise ValueError("Tần số lấy mẫu phải từ 8000 đến 384000 Hz")


def _validate_compression_level(compression_level: int) -> None:
    if not 0 <= compression_level <= 12:
        raise ValueError("Mức nén FLAC phải từ 0 đến 12")


def _resolve_source(source: Path | str) -> Path:
    path = Path(source).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Không tìm thấy tệp: {path}")
    if path.suffix.lower() not in SUPPORTED_EXTENSIONS:
        raise ValueError("Đầu vào phải là tệp .mp3")
    return path


def _destination_for(source: Path, output_dir: Path | str | None) -> Path:
    folder = Path(output_dir).expanduser().resolve() if output_dir else source.parent
    folder.mkdir(parents=True, exist_ok=True)
    destination = folder / f"{source.stem}.flac"
    if destination == source:
        raise ValueError("Tệp đầu ra trùng với tệp đầu vào")
    return destination


def _build_ffmpeg_command(
    ffmpeg: str,
    source: Path,
    temporary_destination: Path,
    sample_rate: int | None,
    compression_level: int,
    preserve_metadata: bool,
) -> list[str]:
    # Mapping the optional video stream keeps an attached MP3 cover when the
    # source contains one. The optional map remains valid for ordinary MP3s.
    command = [
        ffmpeg,
        "-hide_banner",
        "-nostdin",
        "-loglevel",
        "error",
        "-y",
        "-i",
        str(source),
        "-map",
        "0:a:0",
        "-c:a",
        "flac",
        "-compression_level",
        str(compression_level),
    ]
    if preserve_metadata:
        command += [
            "-map",
            "0:v?",
            "-c:v",
            "copy",
            "-disposition:v",
            "attached_pic",
            "-map_metadata",
            "0",
        ]
    if sample_rate is not None:
        command += ["-ar", str(sample_rate)]
    command.append(str(temporary_destination))
    return command


def convert_file(
    source: Path | str,
    output_dir: Path | str | None = None,
    sample_rate: int | None = None,
    overwrite: bool = False,
    preserve_metadata: bool = True,
    compression_level: int = 5,
) -> Path:
    """Convert one MP3 to FLAC and return the final path.

    The positional arguments from the original script remain supported. A
    temporary file is created in the destination directory and atomically
    renamed only after FFmpeg succeeds and produced non-empty output.
    """

    _validate_sample_rate(sample_rate)
    _validate_compression_level(compression_level)
    ffmpeg = _ffmpeg_path()
    source_path = _resolve_source(source)
    destination = _destination_for(source_path, output_dir)
    if destination.exists() and not overwrite:
        raise FileExistsError(f"Tệp đã tồn tại: {destination}")

    temporary_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            prefix=f".{destination.stem}.",
            suffix=".flac",
            dir=destination.parent,
            delete=False,
        ) as handle:
            temporary_path = Path(handle.name)
        command = _build_ffmpeg_command(
            ffmpeg,
            source_path,
            temporary_path,
            sample_rate,
            compression_level,
            preserve_metadata,
        )
        result = subprocess.run(
            command,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            check=False,
        )
        if result.returncode:
            detail = result.stderr.strip() or "FFmpeg chuyển đổi thất bại"
            raise RuntimeError(detail)
        if not temporary_path.is_file() or temporary_path.stat().st_size == 0:
            raise RuntimeError("FFmpeg không tạo được tệp FLAC hợp lệ")
        if destination.exists() and not overwrite:
            raise FileExistsError(f"Tệp đã tồn tại: {destination}")
        os.replace(temporary_path, destination)
        temporary_path = None
        return destination
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)


def collect_mp3_files(inputs: Iterable[Path | str], recursive: bool = False) -> list[Path]:
    """Expand files/directories into a sorted, de-duplicated MP3 list."""

    found: dict[str, Path] = {}
    for item in inputs:
        path = Path(item).expanduser().resolve()
        if path.is_file():
            if path.suffix.lower() in SUPPORTED_EXTENSIONS:
                found[str(path).casefold()] = path
            continue
        if path.is_dir():
            iterator = path.rglob("*") if recursive else path.glob("*")
            for child in iterator:
                if child.is_file() and child.suffix.lower() in SUPPORTED_EXTENSIONS:
                    resolved = child.resolve()
                    found[str(resolved).casefold()] = resolved
            continue
        raise FileNotFoundError(f"Không tìm thấy đường dẫn: {path}")
    return sorted(found.values(), key=lambda path: str(path).casefold())


def convert_files(
    sources: Sequence[Path | str],
    output_dir: Path | str | None = None,
    sample_rate: int | None = None,
    overwrite: bool = False,
    workers: int = 1,
    preserve_metadata: bool = True,
    compression_level: int = 5,
) -> list[ConversionResult]:
    """Convert a batch while retaining input order and individual errors."""

    if workers < 1:
        raise ValueError("Số worker phải lớn hơn hoặc bằng 1")
    _validate_sample_rate(sample_rate)
    _validate_compression_level(compression_level)
    paths = [Path(source) for source in sources]

    def run_one(source: Path) -> ConversionResult:
        try:
            destination = convert_file(
                source,
                output_dir,
                sample_rate,
                overwrite,
                preserve_metadata,
                compression_level,
            )
            return ConversionResult(source=Path(source), destination=destination)
        except (RuntimeError, FileNotFoundError, FileExistsError, ValueError, OSError) as exc:
            return ConversionResult(source=Path(source), destination=None, error=str(exc))

    if workers == 1 or len(paths) < 2:
        return [run_one(path) for path in paths]
    with ThreadPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(run_one, paths))


def schedule_conversions(
    inputs: Sequence[Path | str],
    output_dir: Path | str | None = None,
    *,
    interval_minutes: float = 30.0,
    max_runs: int = 0,
    recursive: bool = False,
    sample_rate: int | None = None,
    overwrite: bool = False,
    workers: int = 1,
    preserve_metadata: bool = True,
    compression_level: int = 5,
    on_cycle: Callable[[int, list[ConversionResult]], None] | None = None,
) -> int:
    """Poll inputs on a 30-minute-style cadence without overlapping runs.

    Existing FLACs are skipped by default. Every discovered pending file is
    handed to one batch, so files in the queue start immediately one after
    another. If a batch runs beyond the next tick, the following scan starts
    as soon as the current batch finishes.
    """

    interval_seconds = float(interval_minutes) * 60.0
    if not math.isfinite(interval_seconds) or interval_seconds <= 0:
        raise ValueError("Khoảng lịch phải lớn hơn 0 phút")
    if max_runs < 0:
        raise ValueError("Số lượt lịch không được âm")
    next_due = time.monotonic()
    run_count = 0
    had_error = False
    while max_runs == 0 or run_count < max_runs:
        delay = next_due - time.monotonic()
        if delay > 0:
            time.sleep(delay)
        run_count += 1
        files = collect_mp3_files(inputs, recursive=recursive)
        pending = []
        for source in files:
            destination = _planned_destination(source, Path(output_dir).expanduser().resolve() if output_dir else None)
            if overwrite or not destination.exists():
                pending.append(source)
        results = convert_files(
            pending,
            output_dir,
            sample_rate,
            overwrite,
            workers,
            preserve_metadata,
            compression_level,
        ) if pending else []
        if on_cycle is not None:
            on_cycle(run_count, results)
        had_error = had_error or not all(item.ok for item in results)
        next_due += interval_seconds
        if next_due < time.monotonic():
            next_due = time.monotonic()
    return 1 if had_error else 0


def _planned_destination(source: Path, output_dir: Path | None) -> Path:
    return (output_dir / f"{source.stem}.flac") if output_dir else source.with_suffix(".flac")


def _print_results(results: Sequence[ConversionResult], as_json_output: bool = False) -> None:
    if as_json_output:
        print(json.dumps([item.as_json() for item in results], ensure_ascii=False, indent=2))
        return
    for item in results:
        if item.ok:
            print(f"OK: {item.source} -> {item.destination}")
        else:
            print(f"LỖI [{item.source}]: {item.error}", file=sys.stderr)


class App(tk.Tk):
    """Small GUI wrapper around the same safe conversion functions."""

    def __init__(self) -> None:
        super().__init__()
        self.title("MP3 sang FLAC")
        self.geometry("700x470")
        self.minsize(600, 400)
        self.files: list[Path] = []
        self.output = tk.StringVar()
        self.rate = tk.StringVar(value="Nguồn (mặc định)")
        self.overwrite = tk.BooleanVar(value=False)
        self.recursive = tk.BooleanVar(value=False)
        self.workers = tk.IntVar(value=1)
        self.status = tk.StringVar(value=WARNING)
        self._running = False

        frame = ttk.Frame(self, padding=14)
        frame.pack(fill="both", expand=True)
        ttk.Label(frame, text="MP3 → FLAC", font=("Segoe UI", 18, "bold")).pack(anchor="w")
        ttk.Label(frame, text=WARNING, wraplength=660).pack(anchor="w", pady=(2, 8))
        buttons = ttk.Frame(frame)
        buttons.pack(fill="x")
        ttk.Button(buttons, text="Thêm MP3...", command=self.add).pack(side="left")
        ttk.Button(buttons, text="Thêm thư mục...", command=self.add_folder).pack(side="left", padx=6)
        ttk.Button(buttons, text="Xóa danh sách", command=self.clear).pack(side="left")
        self.listbox = tk.Listbox(frame, height=11, selectmode=tk.EXTENDED)
        self.listbox.pack(fill="both", expand=True, pady=8)

        row = ttk.Frame(frame)
        row.pack(fill="x", pady=3)
        ttk.Label(row, text="Thư mục đầu ra:").pack(side="left")
        ttk.Entry(row, textvariable=self.output).pack(side="left", fill="x", expand=True, padx=8)
        ttk.Button(row, text="Chọn...", command=self.browse).pack(side="right")

        row = ttk.Frame(frame)
        row.pack(fill="x", pady=3)
        ttk.Label(row, text="Sample rate:").pack(side="left")
        ttk.Combobox(
            row,
            textvariable=self.rate,
            state="readonly",
            values=("Nguồn (mặc định)", "44100 Hz", "48000 Hz", "96000 Hz", "192000 Hz"),
            width=18,
        ).pack(side="left", padx=8)
        ttk.Label(row, text="Worker:").pack(side="left", padx=(12, 3))
        ttk.Spinbox(row, from_=1, to=8, textvariable=self.workers, width=5).pack(side="left")
        ttk.Checkbutton(row, text="Đệ quy thư mục", variable=self.recursive).pack(side="left", padx=10)
        ttk.Checkbutton(row, text="Ghi đè", variable=self.overwrite).pack(side="left")

        self.bar = ttk.Progressbar(frame, mode="determinate")
        self.bar.pack(fill="x", pady=(10, 4))
        self.start_button = ttk.Button(frame, text="Chuyển đổi", command=self.start)
        self.start_button.pack(anchor="e")
        ttk.Label(frame, textvariable=self.status, wraplength=660).pack(anchor="w", pady=6)

    def add(self) -> None:
        for name in filedialog.askopenfilenames(filetypes=(("MP3", "*.mp3"), ("Tất cả tệp", "*.*"))):
            path = Path(name).resolve()
            if path not in self.files and path.suffix.lower() in SUPPORTED_EXTENSIONS:
                self.files.append(path)
                self.listbox.insert("end", str(path))

    def add_folder(self) -> None:
        name = filedialog.askdirectory()
        if not name:
            return
        try:
            paths = collect_mp3_files([name], recursive=self.recursive.get())
        except OSError as exc:
            messagebox.showerror("Lỗi", str(exc))
            return
        for path in paths:
            if path not in self.files:
                self.files.append(path)
                self.listbox.insert("end", str(path))

    def clear(self) -> None:
        self.files.clear()
        self.listbox.delete(0, "end")

    def browse(self) -> None:
        folder = filedialog.askdirectory()
        if folder:
            self.output.set(folder)

    def start(self) -> None:
        if self._running:
            return
        if not self.files:
            messagebox.showinfo("Thông tin", "Hãy chọn ít nhất một tệp MP3.")
            return
        try:
            workers = max(1, int(self.workers.get()))
        except (TypeError, ValueError):
            messagebox.showerror("Lỗi", "Số worker không hợp lệ.")
            return
        rate = None if self.rate.get().startswith("Nguồn") else int(self.rate.get().split()[0])
        folder = Path(self.output.get()).expanduser() if self.output.get().strip() else None
        self._running = True
        self.start_button.configure(state="disabled")
        self.bar.configure(maximum=len(self.files), value=0)
        threading.Thread(
            target=self.worker,
            args=(list(self.files), folder, rate, self.overwrite.get(), workers),
            daemon=True,
        ).start()

    def worker(self, files: list[Path], folder: Path | None, rate: int | None, overwrite: bool, workers: int) -> None:
        results: list[ConversionResult] = []
        completed = 0

        def update(result: ConversionResult) -> None:
            nonlocal completed
            results.append(result)
            completed += 1
            self.after(0, lambda value=completed: self.bar.configure(value=value))

        if workers == 1:
            for source in files:
                update(convert_files([source], folder, rate, overwrite)[0])
        else:
            with ThreadPoolExecutor(max_workers=workers) as pool:
                futures = [pool.submit(convert_files, [source], folder, rate, overwrite) for source in files]
                for future in futures:
                    update(future.result()[0])
        succeeded = sum(item.ok for item in results)
        errors = len(results) - succeeded
        report = "\n".join(str(item.destination) for item in results if item.ok)[:4000]
        if errors:
            report += ("\n\nLỗi:\n" if report else "Lỗi:\n") + "\n".join(
                f"{item.source.name}: {item.error}" for item in results if not item.ok
            )[:4000]
        self.after(0, lambda: self.status.set(f"Hoàn tất: {succeeded}/{len(files)} tệp, lỗi: {errors}"))
        self.after(0, lambda: self.start_button.configure(state="normal"))
        self._running = False
        self.after(0, lambda: messagebox.showinfo("Kết quả", report or "Không có tệp nào được chuyển."))


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Chuyển MP3 sang FLAC an toàn bằng FFmpeg.")
    parser.add_argument("input", nargs="*", help="Một hoặc nhiều tệp/thư mục MP3")
    parser.add_argument("-o", "--output-dir", type=Path, help="Thư mục lưu FLAC")
    parser.add_argument("--sample-rate", type=int, help="Đổi tần số lấy mẫu, ví dụ 48000")
    parser.add_argument("--compression-level", type=int, default=5, help="Mức nén FLAC từ 0 đến 12, mặc định 5")
    parser.add_argument("--workers", type=int, default=1, help="Số tệp xử lý song song, mặc định 1")
    parser.add_argument("--recursive", action="store_true", help="Quét thư mục con khi đầu vào là thư mục")
    parser.add_argument("--overwrite", action="store_true", help="Ghi đè FLAC đã tồn tại")
    parser.add_argument(
        "--preserve-metadata",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Giữ metadata và ảnh bìa nhúng, mặc định bật",
    )
    parser.add_argument("--dry-run", action="store_true", help="Chỉ hiển thị kế hoạch, không chạy FFmpeg")
    parser.add_argument("--json", dest="json_output", action="store_true", help="Xuất kết quả dạng JSON")
    parser.add_argument("--schedule-minutes", type=float, default=0.0, help="Lặp quét và chuyển đổi theo chu kỳ N phút")
    parser.add_argument("--schedule", action="store_true", help="Lặp quét và chuyển đổi mỗi 30 phút")
    parser.add_argument("--schedule-runs", type=int, default=0, help="Số lượt lịch, 0 = chạy liên tục đến khi Ctrl+C")
    parser.add_argument("--gui", action="store_true", help="Mở giao diện đồ họa")
    args = parser.parse_args(argv)

    if args.schedule and args.schedule_minutes <= 0:
        args.schedule_minutes = 30.0
    if args.schedule_runs < 0:
        parser.error("--schedule-runs không được âm")
    if args.schedule_runs and args.schedule_minutes <= 0:
        parser.error("--schedule-runs cần đi cùng --schedule-minutes lớn hơn 0")
    if args.schedule_minutes > 0 and not args.input:
        parser.error("--schedule-minutes cần ít nhất một tệp hoặc thư mục MP3")
    if args.gui or (not args.input and args.schedule_minutes <= 0):
        App().mainloop()
        return 0
    try:
        if args.schedule_minutes > 0:
            def report_cycle(run_no: int, results: list[ConversionResult]) -> None:
                if args.json_output:
                    print(
                        json.dumps(
                            {"cycle": run_no, "results": [item.as_json() for item in results]},
                            ensure_ascii=False,
                        )
                    )
                else:
                    print(f"Lịch chuyển đổi: lượt #{run_no}, {len(results)} tệp mới")
                    _print_results(results)

            try:
                return schedule_conversions(
                    args.input,
                    args.output_dir,
                    interval_minutes=args.schedule_minutes,
                    max_runs=args.schedule_runs,
                    recursive=args.recursive,
                    sample_rate=args.sample_rate,
                    overwrite=args.overwrite,
                    workers=args.workers,
                    preserve_metadata=args.preserve_metadata,
                    compression_level=args.compression_level,
                    on_cycle=report_cycle,
                )
            except KeyboardInterrupt:
                print("Đã dừng lịch chuyển đổi.")
                return 130
        files = collect_mp3_files(args.input, recursive=args.recursive)
        if not files:
            raise FileNotFoundError("Không tìm thấy tệp .mp3 nào trong đầu vào")
        output_dir = args.output_dir.expanduser().resolve() if args.output_dir else None
        if args.dry_run:
            planned = [
                ConversionResult(source=path, destination=_planned_destination(path, output_dir))
                for path in files
            ]
            _print_results(planned, args.json_output)
            return 0
        print(WARNING, file=sys.stderr)
        results = convert_files(
            files,
            output_dir,
            args.sample_rate,
            args.overwrite,
            args.workers,
            args.preserve_metadata,
            args.compression_level,
        )
        _print_results(results, args.json_output)
        return 0 if all(item.ok for item in results) else 1
    except (RuntimeError, FileNotFoundError, FileExistsError, ValueError, OSError) as exc:
        if args.json_output:
            print(json.dumps({"ok": False, "error": str(exc)}, ensure_ascii=False))
        else:
            print(f"Lỗi: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
