"""YouTube MP3 downloader with embedded JPEG cover art & metadata for Audio Upsampler."""

from __future__ import annotations

import importlib.util
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import urllib.parse
from pathlib import Path
from typing import Callable

_SUBPROCESS_FLAGS = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
_YT_HOSTS = {
    "youtube.com",
    "www.youtube.com",
    "m.youtube.com",
    "music.youtube.com",
    "youtu.be",
}
_PCT_RE = re.compile(r"\[download\]\s+(\d+(?:\.\d+)?)%")


def is_youtube_url(text: str) -> bool:
    """Return True if text is an HTTP(S) YouTube or YouTube Music URL."""
    raw = (text or "").strip()
    if not raw:
        return False
    try:
        parsed = urllib.parse.urlparse(raw)
    except ValueError:
        return False
    return parsed.scheme in {"http", "https"} and (parsed.hostname or "").lower() in _YT_HOSTS


def parse_youtube_urls(raw_text: str) -> tuple[list[str], list[str]]:
    """Parse multi-line/comma/whitespace-separated text into deduplicated (valid, invalid) YouTube URLs."""
    valid: list[str] = []
    invalid: list[str] = []
    seen_valid: set[str] = set()
    seen_invalid: set[str] = set()
    for line in (raw_text or "").splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        for tok in re.split(r"[\s,;]+", stripped):
            item = tok.strip()
            if not item:
                continue
            if is_youtube_url(item):
                if item not in seen_valid:
                    seen_valid.add(item)
                    valid.append(item)
            elif item not in seen_invalid:
                seen_invalid.add(item)
                invalid.append(item)
    return valid, invalid


def load_youtube_urls_from_file(path: Path) -> tuple[list[str], list[str]]:
    """Read a text file containing YouTube URLs and return (valid, invalid) lists."""
    text = path.read_text(encoding="utf-8", errors="replace")
    return parse_youtube_urls(text)


def find_ytdlp_cmd() -> list[str]:
    """Locate yt-dlp executable or Python module command."""
    exe = shutil.which("yt-dlp")
    if exe:
        return [exe]
    if importlib.util.find_spec("yt_dlp") is not None:
        return [sys.executable, "-m", "yt_dlp"]
    raise RuntimeError("Chưa cài yt-dlp. Chạy setup.bat hoặc: py -m pip install yt-dlp")


def download_youtube_mp3(
    url: str,
    output_dir: Path,
    *,
    progress_cb: Callable[[float, str], None] | None = None,
    cancel_event: threading.Event | None = None,
    proc_registry: list[subprocess.Popen[str]] | None = None,
    proc_lock: threading.Lock | None = None,
) -> list[Path]:
    """Download YouTube audio as high-quality MP3 with embedded JPEG cover art and metadata."""
    clean_url = (url or "").strip()
    if not is_youtube_url(clean_url):
        raise ValueError(f"Link YouTube không hợp lệ: {url}")

    base_cmd = find_ytdlp_cmd()
    output_dir.mkdir(parents=True, exist_ok=True)
    before_mp3s = {p.resolve(): p.stat().st_mtime_ns for p in output_dir.glob("*.mp3")}

    with tempfile.TemporaryDirectory(prefix="ytdl_meta_") as meta_td:
        manifest_path = Path(meta_td) / "yt_paths.txt"
        cmd = [
            *base_cmd,
            "--newline",
            "--progress",
            "-x",
            "--audio-format",
            "mp3",
            "--audio-quality",
            "0",
            "--embed-thumbnail",
            "--convert-thumbnails",
            "jpg",
            "--add-metadata",
            "--windows-filenames",
            "-o",
            str(output_dir / "%(title)s.%(ext)s"),
            "--print-to-file",
            "after_move:filepath",
            str(manifest_path),
        ]
        if "/playlist" not in clean_url.lower():
            cmd.append("--no-playlist")
        ffmpeg_exe = shutil.which("ffmpeg")
        if ffmpeg_exe:
            cmd += ["--ffmpeg-location", str(Path(ffmpeg_exe).parent)]
        cmd.append(clean_url)

        proc_env = {**os.environ, "PYTHONUTF8": "1", "PYTHONIOENCODING": "utf-8"}
        sub_thread = threading.Thread(
            target=_try_download_yt_sub,
            args=(base_cmd, clean_url, output_dir, ffmpeg_exe, proc_env, cancel_event),
            daemon=True,
        )
        sub_thread.start()

        proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            env=proc_env,
            creationflags=_SUBPROCESS_FLAGS,
        )
        if proc_registry is not None and proc_lock is not None:
            with proc_lock:
                proc_registry.append(proc)

        downloaded: list[Path] = []
        seen: set[Path] = set()
        tail_lines: list[str] = []
        try:
            assert proc.stdout is not None
            for raw_line in proc.stdout:
                if cancel_event is not None and cancel_event.is_set():
                    proc.terminate()
                    break
                line = raw_line.strip()
                if not line:
                    continue
                tail_lines.append(line)
                if len(tail_lines) > 25:
                    tail_lines.pop(0)

                m = _PCT_RE.search(line)
                if m and progress_cb is not None:
                    progress_cb(min(92.0, float(m.group(1))), "tải MP3")
                elif ("[ExtractAudio]" in line or "[EmbedThumbnail]" in line) and progress_cb is not None:
                    progress_cb(95.0, "nhúng ảnh bìa")

            rc = proc.wait()
        finally:
            if proc_registry is not None and proc_lock is not None:
                with proc_lock:
                    if proc in proc_registry:
                        proc_registry.remove(proc)

        if cancel_event is not None and cancel_event.is_set():
            raise InterruptedError("Đã hủy tải YouTube.")
        if rc != 0:
            err_msg = "\n".join(tail_lines[-5:]) if tail_lines else f"yt-dlp exited with code {rc}"
            raise RuntimeError(f"Tải YouTube thất bại: {err_msg}")

        if manifest_path.is_file():
            for raw_p in manifest_path.read_text(encoding="utf-8", errors="replace").splitlines():
                line_p = raw_p.strip()
                if not line_p:
                    continue
                cand = Path(line_p)
                if cand.suffix.lower() == ".mp3" and cand.is_file() and cand not in seen:
                    seen.add(cand)
                    downloaded.append(cand)

        if not downloaded:
            changed = [
                p for p in output_dir.glob("*.mp3")
                if p.is_file() and (p.resolve() not in before_mp3s or p.stat().st_mtime_ns != before_mp3s[p.resolve()])
            ]
            changed.sort(key=lambda p: p.stat().st_mtime_ns, reverse=True)
            for cand in changed:
                if cand not in seen:
                    seen.add(cand)
                    downloaded.append(cand)

        if not downloaded:
            raise RuntimeError("yt-dlp hoàn tất nhưng không tạo được tệp .mp3 nào.")

    if ffmpeg_exe:
        if progress_cb is not None:
            progress_cb(98.0, "nâng ảnh bìa 4K")
        for mp3_path in downloaded:
            upgrade_mp3_cover_4k(mp3_path, ffmpeg_exe)

    if not (cancel_event is not None and cancel_event.is_set()):
        sub_thread.join(timeout=2.0)

    if progress_cb is not None:
        progress_cb(100.0, "xong MP3")
    return downloaded


def _try_download_yt_sub(
    base_cmd: list[str],
    clean_url: str,
    output_dir: Path,
    ffmpeg_exe: str | None,
    proc_env: dict[str, str],
    cancel_event: threading.Event | None = None,
) -> None:
    """Best-effort download of original YouTube captions (.srt/.vtt) without failing the main MP3 download."""
    if cancel_event is not None and cancel_event.is_set():
        return
    cmd = [
        *base_cmd,
        "--skip-download",
        "--write-subs",
        "--write-auto-subs",
        "--sub-langs",
        "vi-orig,en-orig",
        "--ignore-errors",
        "--windows-filenames",
        "-o",
        str(output_dir / "%(title)s.%(ext)s"),
    ]
    if "/playlist" not in clean_url.lower():
        cmd.append("--no-playlist")
    if ffmpeg_exe:
        cmd += ["--ffmpeg-location", str(Path(ffmpeg_exe).parent)]
    cmd.append(clean_url)
    try:
        subprocess.run(
            cmd, capture_output=True, text=True, encoding="utf-8", errors="replace",
            env=proc_env, timeout=15, creationflags=_SUBPROCESS_FLAGS,
        )
    except Exception:
        pass


def upgrade_mp3_cover_4k(mp3_path: Path, ffmpeg: str) -> bool:
    """Upscale embedded MP3 cover art to crisp 4K (3840px long edge, Lanczos + unsharp, 4:4:4 JPEG) without re-encoding audio."""
    if not mp3_path.is_file():
        return False
    vf = (
        "scale='if(gte(iw,ih),3840,-2)':'if(gte(iw,ih),-2,3840)':"
        "flags=lanczos+accurate_rnd+full_chroma_int,"
        "unsharp=5:5:0.85:5:5:0.35"
    )
    with tempfile.TemporaryDirectory(prefix="yt4k_") as td:
        tmp_dir = Path(td)
        cover_jpg = tmp_dir / "cover_4k.jpg"
        tmp_mp3 = mp3_path.with_name(f"._tmp4k_{mp3_path.name}")
        try:
            r1 = subprocess.run(
                [
                    ffmpeg, "-hide_banner", "-nostdin", "-y", "-v", "error",
                    "-i", str(mp3_path), "-map", "0:v:0", "-frames:v", "1",
                    "-vf", vf, "-pix_fmt", "yuvj444p", "-q:v", "2", str(cover_jpg),
                ],
                capture_output=True, text=True, encoding="utf-8", errors="replace",
                creationflags=_SUBPROCESS_FLAGS,
            )
            if r1.returncode or not cover_jpg.is_file() or cover_jpg.stat().st_size == 0:
                return False

            r2 = subprocess.run(
                [
                    ffmpeg, "-hide_banner", "-nostdin", "-y", "-v", "error",
                    "-i", str(mp3_path), "-i", str(cover_jpg),
                    "-map", "0:a:0", "-map", "1:v:0",
                    "-c:a", "copy", "-c:v", "copy",
                    "-map_metadata", "0", "-id3v2_version", "3",
                    "-disposition:v:0", "attached_pic",
                    "-metadata:s:v", "title=Album cover",
                    "-metadata:s:v", "comment=Cover (front)",
                    str(tmp_mp3),
                ],
                capture_output=True, text=True, encoding="utf-8", errors="replace",
                creationflags=_SUBPROCESS_FLAGS,
            )
            if r2.returncode or not tmp_mp3.is_file() or tmp_mp3.stat().st_size == 0:
                tmp_mp3.unlink(missing_ok=True)
                return False
            tmp_mp3.replace(mp3_path)
            return True
        except Exception:
            tmp_mp3.unlink(missing_ok=True)
            return False
