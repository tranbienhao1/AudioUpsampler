"""Streaming FFmpeg float32 PCM pipe reader for constant-memory AI audio inference."""

from __future__ import annotations

import os
from pathlib import Path
import shutil
import subprocess
import threading
from typing import Iterator

import numpy as np

_SUBPROCESS_FLAGS = getattr(subprocess, "CREATE_NO_WINDOW", 0) if os.name == "nt" else 0


def probe_duration_sec(source: Path) -> float:
    """Return audio duration in seconds via ffprobe, or 0.0 on failure."""
    ffprobe = shutil.which("ffprobe")
    if not ffprobe:
        return 0.0
    try:
        res = subprocess.run(
            [
                ffprobe,
                "-v",
                "error",
                "-show_entries",
                "format=duration",
                "-of",
                "default=nk=1:nw=1",
                str(source),
            ],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            creationflags=_SUBPROCESS_FLAGS,
        )
        return max(0.0, float((res.stdout or "").strip() or "0"))
    except Exception:
        return 0.0


class StreamingPcmReader:
    """Context manager streaming float32 PCM chunks from FFmpeg with bounded RAM."""

    def __init__(
        self,
        source: Path,
        sample_rate: int | None = 48000,
        channels: int = 2,
        af: str | None = None,
    ) -> None:
        self.source = Path(source)
        self.sample_rate = sample_rate
        self.channels = max(1, min(2, int(channels or 2)))
        self.af = af
        self.proc: subprocess.Popen[bytes] | None = None
        self._stderr_chunks: list[bytes] = []
        self._err_thread: threading.Thread | None = None
        self.total_frames_read: int = 0

    def __enter__(self) -> StreamingPcmReader:
        ffmpeg = shutil.which("ffmpeg")
        if not ffmpeg:
            raise RuntimeError("Không tìm thấy FFmpeg trong PATH.")
        cmd = [
            ffmpeg,
            "-hide_banner",
            "-nostdin",
            "-v",
            "error",
            "-i",
            str(self.source),
            "-map",
            "0:a:0",
            "-vn",
        ]
        if self.af:
            cmd += ["-af", self.af]
        if self.sample_rate is not None and self.sample_rate > 0:
            cmd += ["-ar", str(self.sample_rate)]
        cmd += ["-ac", str(self.channels), "-f", "f32le", "pipe:1"]

        self.proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            creationflags=_SUBPROCESS_FLAGS,
        )

        def _drain_err() -> None:
            if self.proc is not None and self.proc.stderr is not None:
                try:
                    self._stderr_chunks.append(self.proc.stderr.read())
                except Exception:
                    pass

        self._err_thread = threading.Thread(target=_drain_err, daemon=True)
        self._err_thread.start()
        return self

    def _read_exact_frames(self, n_frames: int) -> np.ndarray:
        assert self.proc is not None and self.proc.stdout is not None
        frame_bytes = self.channels * 4
        target_bytes = n_frames * frame_bytes
        buf = bytearray()
        while len(buf) < target_bytes:
            chunk = self.proc.stdout.read(target_bytes - len(buf))
            if not chunk:
                break
            buf.extend(chunk)
        usable = (len(buf) // frame_bytes) * frame_bytes
        if usable <= 0:
            return np.zeros((0, self.channels), dtype=np.float32)
        arr = np.frombuffer(bytes(buf[:usable]), dtype=np.float32).reshape(-1, self.channels).copy()
        self.total_frames_read += len(arr)
        return arr

    def iter_chunks(
        self,
        chunk_frames: int,
        overlap_frames: int,
        cancel_event: threading.Event | None = None,
    ) -> Iterator[tuple[int, np.ndarray, bool]]:
        """Yield (start_frame, chunk_f32[N, ch], is_last) with fixed overlap."""
        if self.proc is None or self.proc.stdout is None:
            raise RuntimeError("StreamingPcmReader chưa được mở.")
        chunk_frames = max(1, int(chunk_frames))
        overlap_frames = max(0, min(chunk_frames - 1, int(overlap_frames)))
        step_frames = chunk_frames - overlap_frames

        if cancel_event and cancel_event.is_set():
            raise InterruptedError("Đã hủy")

        # Prime first chunk + 1-frame lookahead to detect exact EOF cleanly
        cur_buf = self._read_exact_frames(chunk_frames)
        if len(cur_buf) == 0:
            rc = self.proc.wait()
            if self._err_thread is not None:
                self._err_thread.join(timeout=1.0)
            err_txt = b"".join(self._stderr_chunks).decode("utf-8", errors="replace").strip()
            if rc:
                raise RuntimeError(err_txt or "Decode PCM streaming thất bại")
            raise RuntimeError("Không đọc được dữ liệu âm thanh đầu vào.")

        lookahead = self._read_exact_frames(1) if len(cur_buf) == chunk_frames else np.zeros((0, self.channels), dtype=np.float32)
        start_pos = 0

        while True:
            if cancel_event and cancel_event.is_set():
                raise InterruptedError("Đã hủy")

            is_last = len(lookahead) == 0
            yield start_pos, cur_buf, is_last
            if is_last:
                break

            tail = cur_buf[-overlap_frames:] if overlap_frames > 0 else np.zeros((0, self.channels), dtype=np.float32)
            need_new = max(0, step_frames - len(lookahead))
            more = self._read_exact_frames(need_new) if need_new > 0 else np.zeros((0, self.channels), dtype=np.float32)
            new_part = np.concatenate([lookahead, more], axis=0) if len(more) else lookahead
            cur_buf = np.concatenate([tail, new_part], axis=0) if len(tail) else new_part
            start_pos += step_frames

            if len(new_part) < step_frames:
                lookahead = np.zeros((0, self.channels), dtype=np.float32)
            else:
                lookahead = self._read_exact_frames(1)

        rc = self.proc.wait()
        if self._err_thread is not None:
            self._err_thread.join(timeout=1.0)
        if rc and not (cancel_event and cancel_event.is_set()):
            err_txt = b"".join(self._stderr_chunks).decode("utf-8", errors="replace").strip()
            raise RuntimeError(err_txt or f"FFmpeg PCM stream lỗi (code {rc})")

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        proc = self.proc
        self.proc = None
        if proc is not None:
            try:
                if proc.stdout is not None:
                    proc.stdout.close()
            except Exception:
                pass
            try:
                if proc.poll() is None:
                    proc.terminate()
                    try:
                        proc.wait(timeout=1.5)
                    except Exception:
                        proc.kill()
            except Exception:
                pass
            try:
                if proc.stderr is not None:
                    proc.stderr.close()
            except Exception:
                pass
        if self._err_thread is not None:
            self._err_thread.join(timeout=0.5)
