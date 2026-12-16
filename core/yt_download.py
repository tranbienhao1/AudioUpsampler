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
YT_AUDIO_EXTS: tuple[str, ...] = (".opus", ".webm", ".m4a", ".ogg", ".mp3", ".aac", ".flac", ".wav")
_COVER_EXTS: tuple[str, ...] = (".jpg", ".jpeg", ".png", ".webp")
_YT_HOSTS = {
    "youtube.com",
    "www.youtube.com",
    "m.youtube.com",
    "music.youtube.com",
    "youtu.be",
}
_PCT_RE = re.compile(r"\[download\]\s+(\d+(?:\.\d+)?)%")
_INVISIBLE_RE = re.compile(r"[\u115f\u1160\u200b-\u200f\u202a-\u202e\u2060-\u206f\u2800\u3164\ufeff\uffa0]+")
_VID_ID_RE = re.compile(r"(?:[?&]v=|youtu\.be/)([A-Za-z0-9_-]{6,})")


def _sanitize_downloaded_stem(mp3_path: Path, clean_url: str) -> Path:
    """Replace invisible-Unicode YouTube stems (e.g. U+3164) with a readable filename."""
    old_stem = mp3_path.stem
    cleaned = _INVISIBLE_RE.sub("", old_stem).strip(" .-_")
    if cleaned == old_stem:
        return mp3_path
    if not cleaned:
        m = _VID_ID_RE.search(clean_url)
        cleaned = f"youtube_{m.group(1)}" if m else "youtube_audio"

    target = mp3_path.with_name(f"{cleaned}{mp3_path.suffix}")
    idx = 1
    while target.exists() and target.resolve() != mp3_path.resolve():
        target = mp3_path.with_name(f"{cleaned}_{idx}{mp3_path.suffix}")
        idx += 1

    try:
        mp3_path.rename(target)
        new_stem = target.stem
        for ext in (".srt", ".vtt", ".lrc", *_COVER_EXTS):
            for sidecar in mp3_path.parent.glob(f"{old_stem}*{ext}"):
                if not sidecar.name.startswith(old_stem):
                    continue
                suffix_part = sidecar.name[len(old_stem):]
                if not suffix_part.startswith("."):
                    continue
                side_target = mp3_path.with_name(f"{new_stem}{suffix_part}")
                if not side_target.exists():
                    try:
                        sidecar.rename(side_target)
                    except OSError:
                        pass
        return target
    except OSError:
        return mp3_path


def find_sidecar_cover(audio_path: Path) -> Path | None:
    """Return a sibling cover image (<stem>.jpg/.jpeg/.png/.webp) if present."""
    for ext in _COVER_EXTS:
        cand = audio_path.with_suffix(ext)
        if cand.is_file() and cand.stat().st_size > 0:
            return cand
    return None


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


_YT_NOISE_PARAMS = frozenset(
    {"si", "pp", "t", "feature", "ab_channel", "utm_source", "utm_medium", "utm_campaign"}
)
_SHORTS_ID_RE = re.compile(r"^/shorts/([A-Za-z0-9_-]{6,})")


def extract_yt_video_id(url: str) -> str:
    """Extract YouTube video ID from watch, youtu.be, or shorts URL (empty for playlists)."""
    raw = (url or "").strip()
    if not raw:
        return ""
    try:
        parsed = urllib.parse.urlparse(raw)
    except ValueError:
        return ""
    host = (parsed.hostname or "").lower()
    if host not in _YT_HOSTS:
        return ""
    path = parsed.path or ""
    if "/playlist" in path.lower():
        return ""
    if host == "youtu.be":
        cand = path.strip("/").split("/", 1)[0]
        return cand if re.fullmatch(r"[A-Za-z0-9_-]{6,}", cand) else ""
    m_shorts = _SHORTS_ID_RE.match(path)
    if m_shorts:
        return m_shorts.group(1)
    qs = urllib.parse.parse_qs(parsed.query, keep_blank_values=False)
    v_vals = qs.get("v")
    if v_vals and re.fullmatch(r"[A-Za-z0-9_-]{6,}", v_vals[0]):
        return v_vals[0]
    m = _VID_ID_RE.search(raw)
    return m.group(1) if m else ""


def canonicalize_youtube_url(url: str) -> str:
    """Strip noisy tracking/timestamp query params while preserving host and video/playlist identity."""
    raw = (url or "").strip()
    if not raw:
        return ""
    try:
        parsed = urllib.parse.urlparse(raw)
    except ValueError:
        return raw
    if not parsed.query:
        return raw
    pairs = urllib.parse.parse_qsl(parsed.query, keep_blank_values=False)
    kept = [(k, v) for k, v in pairs if k.lower() not in _YT_NOISE_PARAMS]
    new_query = urllib.parse.urlencode(kept)
    return urllib.parse.urlunparse(parsed._replace(query=new_query, fragment=""))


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
                canon = canonicalize_youtube_url(item)
                if canon not in seen_valid:
                    seen_valid.add(canon)
                    valid.append(canon)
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


def _detect_js_runtime_args() -> list[str]:
    """Return yt-dlp JS runtime and remote EJS solver args when available."""
    for name in ("deno", "node", "bun"):
        exe = shutil.which(name)
        if exe:
            return ["--js-runtimes", f"{name}:{exe}", "--remote-components", "ejs:github"]
    return ["--remote-components", "ejs:github"]


def update_ytdlp() -> tuple[bool, str]:
    """Update yt-dlp binary or pip-installed Python package to latest version."""
    exe = shutil.which("yt-dlp")
    if exe:
        exe_p = Path(exe)
        owner_py = exe_p.parent.parent / "python.exe"
        if exe_p.parent.name.lower() == "scripts" and owner_py.is_file():
            cmd = [str(owner_py), "-m", "pip", "install", "-U", "yt-dlp"]
        else:
            cmd = [exe, "-U"]
    else:
        cmd = [sys.executable, "-m", "pip", "install", "-U", "yt-dlp"]
    try:
        res = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=120,
            creationflags=_SUBPROCESS_FLAGS,
        )
        raw = ((res.stdout or "") + "\n" + (res.stderr or "")).strip()
        if res.returncode != 0 and cmd[-1] == "-U" and any(k in raw.lower() for k in ("pip", "pypi", "wheel")):
            res = subprocess.run(
                [sys.executable, "-m", "pip", "install", "-U", "yt-dlp"],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=120,
                creationflags=_SUBPROCESS_FLAGS,
            )
            raw = ((res.stdout or "") + "\n" + (res.stderr or "")).strip()
        out = raw.splitlines()
        msg = "\n".join(out[-5:]) if out else f"exit={res.returncode}"
        if res.returncode == 0 and exe:
            try:
                vr = subprocess.run(
                    [exe, "--version"],
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    timeout=10,
                    creationflags=_SUBPROCESS_FLAGS,
                )
                ver = (vr.stdout or "").strip()
                if ver:
                    msg = f"yt-dlp {ver}\n{msg}"
            except Exception:
                pass
        return res.returncode == 0, msg
    except Exception as exc:
        return False, str(exc)


def download_youtube_mp3(
    url: str,
    output_dir: Path,
    *,
    progress_cb: Callable[[float, str], None] | None = None,
    cancel_event: threading.Event | None = None,
    proc_registry: list[subprocess.Popen[str]] | None = None,
    proc_lock: threading.Lock | None = None,
    sponsorblock: bool = False,
    cookies_from_browser: str | None = None,
    split_chapters: bool = False,
) -> list[Path]:
    """Download native best YouTube audio stream (no MP3 re-encode) + 4K cover art & metadata."""
    clean_url = (url or "").strip()
    if not is_youtube_url(clean_url):
        raise ValueError(f"Link YouTube không hợp lệ: {url}")
    if cancel_event is not None and cancel_event.is_set():
        raise InterruptedError("Đã hủy tải YouTube.")

    base_cmd = find_ytdlp_cmd()
    output_dir = output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    before_files = {
        p.resolve(): p.stat().st_mtime_ns
        for p in output_dir.iterdir()
        if p.is_file() and p.suffix.lower() in YT_AUDIO_EXTS
    }
    cookie_browser = (cookies_from_browser or "").strip()

    with tempfile.TemporaryDirectory(prefix="ytdl_meta_") as meta_td:
        manifest_path = Path(meta_td) / "yt_paths.txt"
        js_args = _detect_js_runtime_args()
        base_dl_cmd = [
            *base_cmd,
            "--newline",
            "--progress",
            "-f",
            "bestaudio[acodec*=opus]/bestaudio[ext=m4a]/bestaudio/best",
            "--write-thumbnail",
            "--convert-thumbnails",
            "jpg",
            "--add-metadata",
            "--windows-filenames",
            "--retries",
            "3",
            "--fragment-retries",
            "5",
            *js_args,
            "-o",
            str(output_dir / "%(title)s.%(ext)s"),
            "--print-to-file",
            "after_move:filepath",
            str(manifest_path),
        ]
        if cookie_browser and cookie_browser.lower() not in {"off", "none", "tắt"}:
            base_dl_cmd += ["--cookies-from-browser", cookie_browser]
        if "/playlist" not in clean_url.lower():
            base_dl_cmd.append("--no-playlist")
        if sponsorblock:
            base_dl_cmd += ["--sponsorblock-remove", "music_offtopic"]
        if split_chapters:
            base_dl_cmd += [
                "--split-chapters",
                "-o",
                f"chapter:{output_dir / '%(section_number)02d - %(section_title)s.%(ext)s'}",
            ]
        ffmpeg_exe = shutil.which("ffmpeg")
        if ffmpeg_exe:
            base_dl_cmd += ["--ffmpeg-location", str(Path(ffmpeg_exe).parent)]

        proc_env = {**os.environ, "PYTHONUTF8": "1", "PYTHONIOENCODING": "utf-8"}
        sub_thread = threading.Thread(
            target=_try_download_yt_sub,
            args=(base_cmd, clean_url, output_dir, ffmpeg_exe, proc_env, cancel_event, cookie_browser),
            daemon=True,
        )
        sub_thread.start()

        downloaded: list[Path] = []
        seen: set[Path] = set()
        attempts = [
            [*base_dl_cmd, clean_url],
            [
                *base_dl_cmd,
                "--extractor-args",
                "youtube:player_client=tv,web_safari,default",
                "-f",
                "bestaudio[protocol*=m3u8]/bestaudio/best",
                clean_url,
            ],
        ]
        rc = 1
        tail_lines: list[str] = []
        for attempt_idx, cmd in enumerate(attempts):
            if attempt_idx > 0 and progress_cb is not None:
                progress_cb(5.0, "thử lại kênh dự phòng")
            tail_lines = []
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
                        progress_cb(min(92.0, float(m.group(1))), "tải audio gốc")
                    elif ("[ExtractAudio]" in line or "[ThumbnailsConvertor]" in line or "[EmbedThumbnail]" in line) and progress_cb is not None:
                        progress_cb(95.0, "xử lý ảnh bìa")

                rc = proc.wait()
            finally:
                try:
                    if proc.stdout is not None:
                        proc.stdout.close()
                except Exception:
                    pass
                if proc_registry is not None and proc_lock is not None:
                    with proc_lock:
                        if proc in proc_registry:
                            proc_registry.remove(proc)

            if cancel_event is not None and cancel_event.is_set():
                raise InterruptedError("Đã hủy tải YouTube.")
            if rc == 0:
                break
            err_joined = "\n".join(tail_lines).lower()
            retry_tokens = (
                "403", "forbidden", "429", "http error 5", "timed out",
                "connection reset", "unable to download", "fragment",
            )
            if attempt_idx == 0 and any(tok in err_joined for tok in retry_tokens):
                continue
            break

        if rc != 0:
            err_msg = "\n".join(tail_lines[-5:]) if tail_lines else f"yt-dlp exited with code {rc}"
            raise RuntimeError(f"Tải YouTube thất bại: {err_msg}")

        if manifest_path.is_file():
            for raw_p in manifest_path.read_text(encoding="utf-8", errors="replace").splitlines():
                line_p = raw_p.strip()
                if not line_p:
                    continue
                cand = Path(line_p)
                if cand.suffix.lower() in YT_AUDIO_EXTS and cand.is_file() and cand not in seen:
                    seen.add(cand)
                    downloaded.append(cand)

        if split_chapters:
            chapter_files = [
                p for p in output_dir.iterdir()
                if p.is_file()
                and p.suffix.lower() in YT_AUDIO_EXTS
                and (p.resolve() not in before_files or p.stat().st_mtime_ns != before_files[p.resolve()])
            ]
            chapter_files.sort(key=lambda p: p.name)
            main_cover = None
            for d_p in downloaded:
                main_cover = find_sidecar_cover(d_p)
                if main_cover is not None:
                    break
            if len(chapter_files) > len(downloaded):
                # Remove unsplit parent container when chapter files were emitted
                parent_set = {p.resolve() for p in downloaded}
                split_only = [p for p in chapter_files if p.resolve() not in parent_set]
                if split_only:
                    for p_parent in downloaded:
                        p_parent.unlink(missing_ok=True)
                    downloaded = split_only
                    if main_cover is not None and main_cover.is_file():
                        for ch_p in downloaded:
                            ch_jpg = ch_p.with_suffix(main_cover.suffix)
                            if not ch_jpg.exists():
                                try:
                                    shutil.copy2(main_cover, ch_jpg)
                                except OSError:
                                    pass

        if not downloaded:
            changed = [
                p for p in output_dir.iterdir()
                if p.is_file()
                and p.suffix.lower() in YT_AUDIO_EXTS
                and (p.resolve() not in before_files or p.stat().st_mtime_ns != before_files[p.resolve()])
            ]
            changed.sort(key=lambda p: p.stat().st_mtime_ns, reverse=True)
            for cand in changed:
                if cand not in seen:
                    seen.add(cand)
                    downloaded.append(cand)

        if not downloaded:
            raise RuntimeError("yt-dlp hoàn tất nhưng không tạo được tệp âm thanh nào.")

    downloaded = [_sanitize_downloaded_stem(p, clean_url) for p in downloaded]

    if ffmpeg_exe:
        if progress_cb is not None:
            progress_cb(98.0, "nâng ảnh bìa 4K")
        for audio_path in downloaded:
            upgrade_cover_4k(audio_path, ffmpeg_exe)

    if not (cancel_event is not None and cancel_event.is_set()):
        sub_thread.join(timeout=2.0)

    if progress_cb is not None:
        progress_cb(100.0, "xong audio gốc")
    return downloaded


download_youtube_audio = download_youtube_mp3


def _try_download_yt_sub(
    base_cmd: list[str],
    clean_url: str,
    output_dir: Path,
    ffmpeg_exe: str | None,
    proc_env: dict[str, str],
    cancel_event: threading.Event | None = None,
    cookies_from_browser: str | None = None,
) -> None:
    """Best-effort download of original YouTube captions (.srt/.vtt) without failing the main download."""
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
        *_detect_js_runtime_args(),
        "-o",
        str(output_dir / "%(title)s.%(ext)s"),
    ]
    if cookies_from_browser and cookies_from_browser.lower() not in {"off", "none", "tắt"}:
        cmd += ["--cookies-from-browser", cookies_from_browser]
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


def upgrade_cover_4k(audio_path: Path, ffmpeg: str) -> bool:
    """Upscale sidecar or embedded cover art to crisp 4K (3840px, 4:4:4 JPEG) without re-encoding audio."""
    if not audio_path.is_file():
        return False
    vf = (
        "crop='if(gt(iw/ih,1.25),ih,iw)':'if(gt(ih/iw,1.25),iw,ih)',"
        "scale='if(gte(iw,ih),3840,-2)':'if(gte(iw,ih),-2,3840)':"
        "flags=lanczos+accurate_rnd+full_chroma_int,"
        "unsharp=5:5:0.85:5:5:0.35"
    )
    sidecar = find_sidecar_cover(audio_path)
    sidecar_jpg = audio_path.with_suffix(".jpg")
    with tempfile.TemporaryDirectory(prefix="yt4k_") as td:
        tmp_dir = Path(td)
        raw_cover = tmp_dir / "raw_cover.jpg"
        cover_jpg = tmp_dir / "cover_4k.jpg"
        try:
            if sidecar is not None:
                r0 = subprocess.run(
                    [
                        ffmpeg, "-hide_banner", "-nostdin", "-y", "-v", "error",
                        "-i", str(sidecar),
                        "-vf", "crop='if(gt(iw/ih,1.25),ih,iw)':'if(gt(ih/iw,1.25),iw,ih)'",
                        "-q:v", "2", str(raw_cover),
                    ],
                    capture_output=True, text=True, encoding="utf-8", errors="replace", creationflags=_SUBPROCESS_FLAGS,
                )
                src_for_fb = sidecar
                fb_map = ["-i", str(sidecar)]
            else:
                r0 = subprocess.run(
                    [
                        ffmpeg, "-hide_banner", "-nostdin", "-y", "-v", "error",
                        "-i", str(audio_path), "-map", "0:v:0", "-frames:v", "1",
                        "-vf", "crop='if(gt(iw/ih,1.25),ih,iw)':'if(gt(ih/iw,1.25),iw,ih)'",
                        "-q:v", "2", str(raw_cover),
                    ],
                    capture_output=True, text=True, encoding="utf-8", errors="replace", creationflags=_SUBPROCESS_FLAGS,
                )
                src_for_fb = audio_path
                fb_map = ["-i", str(audio_path), "-map", "0:v:0", "-frames:v", "1"]

            used_ai_sr = False
            if r0.returncode == 0 and raw_cover.is_file() and raw_cover.stat().st_size > 0:
                try:
                    import ai_cover_sr

                    if ai_cover_sr.is_available():
                        used_ai_sr = ai_cover_sr.upscale_cover_4x(raw_cover, cover_jpg, max_edge=3840, ffmpeg=ffmpeg)
                except Exception:
                    used_ai_sr = False

            if not used_ai_sr:
                if not src_for_fb.is_file():
                    return False
                r1 = subprocess.run(
                    [
                        ffmpeg, "-hide_banner", "-nostdin", "-y", "-v", "error",
                        *fb_map, "-vf", vf, "-pix_fmt", "yuvj444p", "-q:v", "2", str(cover_jpg),
                    ],
                    capture_output=True, text=True, encoding="utf-8", errors="replace",
                    creationflags=_SUBPROCESS_FLAGS,
                )
                if r1.returncode or not cover_jpg.is_file() or cover_jpg.stat().st_size == 0:
                    return False

            shutil.copy2(cover_jpg, sidecar_jpg)
            if sidecar is not None and sidecar.resolve() != sidecar_jpg.resolve():
                sidecar.unlink(missing_ok=True)

            if audio_path.suffix.lower() not in {".mp3", ".m4a"}:
                return True

            tmp_audio = audio_path.with_name(f"._tmp4k_{audio_path.name}")
            r2 = subprocess.run(
                [
                    ffmpeg, "-hide_banner", "-nostdin", "-y", "-v", "error",
                    "-i", str(audio_path), "-i", str(cover_jpg),
                    "-map", "0:a:0", "-map", "1:v:0",
                    "-c:a", "copy", "-c:v", "copy",
                    "-map_metadata", "0",
                    *(["-id3v2_version", "3"] if audio_path.suffix.lower() == ".mp3" else []),
                    "-disposition:v:0", "attached_pic",
                    "-metadata:s:v", "title=Album cover",
                    "-metadata:s:v", "comment=Cover (front)",
                    str(tmp_audio),
                ],
                capture_output=True, text=True, encoding="utf-8", errors="replace",
                creationflags=_SUBPROCESS_FLAGS,
            )
            if r2.returncode or not tmp_audio.is_file() or tmp_audio.stat().st_size == 0:
                tmp_audio.unlink(missing_ok=True)
                return True
            tmp_audio.replace(audio_path)
            return True
        except Exception:
            return False


def upgrade_mp3_cover_4k(mp3_path: Path, ffmpeg: str) -> bool:
    """Backward-compatible wrapper for upgrade_cover_4k."""
    return upgrade_cover_4k(mp3_path, ffmpeg)
