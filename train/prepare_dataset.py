"""Create paired (degraded, clean) WAV datasets from lossless 48 kHz+ music using FFmpeg."""

from __future__ import annotations

import argparse
import csv
import os
from pathlib import Path
import random
import shutil
import subprocess
import sys
import tempfile

_AUDIO_EXTS = {".flac", ".wav", ".aiff", ".aif", ".alac", ".wv"}
_SUBPROCESS_FLAGS = getattr(subprocess, "CREATE_NO_WINDOW", 0) if os.name == "nt" else 0


def _probe_duration(ffprobe: str, path: Path) -> float:
    cmd = [
        ffprobe, "-v", "error", "-show_entries", "format=duration",
        "-of", "default=noprint_wrappers=1:nokey=1", str(path),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, creationflags=_SUBPROCESS_FLAGS)
    if res.returncode != 0:
        return 0.0
    try:
        return max(0.0, float(res.stdout.strip()))
    except ValueError:
        return 0.0


def _degrade_segment(
    ffmpeg: str,
    clean_wav: Path,
    degraded_wav: Path,
    profile: str,
    sr_out: int,
    rng: random.Random,
) -> None:
    """Apply realistic codec/bandwidth degradation and decode back to PCM WAV."""
    with tempfile.TemporaryDirectory(prefix="prep_deg_") as td:
        tmp = Path(td)
        if profile == "youtube_v0":
            # Simulates YouTube Opus -> yt-dlp LAME V0 MP3
            opus = tmp / "mid.opus"
            mp3 = tmp / "mid.mp3"
            subprocess.run(
                [ffmpeg, "-hide_banner", "-nostdin", "-y", "-v", "error",
                 "-i", str(clean_wav), "-c:a", "libopus", "-b:a", "128k", str(opus)],
                check=True, creationflags=_SUBPROCESS_FLAGS,
            )
            subprocess.run(
                [ffmpeg, "-hide_banner", "-nostdin", "-y", "-v", "error",
                 "-i", str(opus), "-c:a", "libmp3lame", "-q:a", "0", str(mp3)],
                check=True, creationflags=_SUBPROCESS_FLAGS,
            )
            enc = mp3
        elif profile == "mp3_low":
            bitrate = rng.choice(["128k", "160k", "192k"])
            mp3 = tmp / "mid.mp3"
            subprocess.run(
                [ffmpeg, "-hide_banner", "-nostdin", "-y", "-v", "error",
                 "-i", str(clean_wav), "-c:a", "libmp3lame", "-b:a", bitrate, str(mp3)],
                check=True, creationflags=_SUBPROCESS_FLAGS,
            )
            enc = mp3
        elif profile == "lowpass_12k":
            # Exact AP-BWE 12 kHz -> 48 kHz domain
            subprocess.run(
                [ffmpeg, "-hide_banner", "-nostdin", "-y", "-v", "error",
                 "-i", str(clean_wav), "-af", f"aresample=12000,aresample={sr_out}",
                 "-ac", "2", "-c:a", "pcm_f32le", str(degraded_wav)],
                check=True, creationflags=_SUBPROCESS_FLAGS,
            )
            return
        elif profile == "mixed":
            chosen = rng.choice(["youtube_v0", "mp3_low", "lowpass_12k"])
            _degrade_segment(ffmpeg, clean_wav, degraded_wav, chosen, sr_out, rng)
            return
        else:
            raise ValueError(f"Unknown profile: {profile}")

        subprocess.run(
            [ffmpeg, "-hide_banner", "-nostdin", "-y", "-v", "error",
             "-i", str(enc), "-ar", str(sr_out), "-ac", "2", "-c:a", "pcm_f32le", str(degraded_wav)],
            check=True, creationflags=_SUBPROCESS_FLAGS,
        )


def build_dataset(
    input_dir: Path,
    output_dir: Path,
    *,
    profile: str = "mixed",
    sr: int = 48000,
    seg_sec: float = 8.0,
    segs_per_track: int = 8,
    val_ratio: float = 0.1,
    seed: int = 42,
) -> tuple[int, int]:
    ffmpeg = shutil.which("ffmpeg")
    ffprobe = shutil.which("ffprobe")
    if not ffmpeg or not ffprobe:
        raise RuntimeError("Cần cài FFmpeg và ffprobe trong PATH.")

    files = sorted(
        p for p in input_dir.rglob("*")
        if p.is_file() and p.suffix.lower() in _AUDIO_EXTS
    )
    if not files:
        raise RuntimeError(f"Không tìm thấy file lossless (.flac/.wav) nào trong {input_dir}")

    rng = random.Random(seed)
    clean_dir = output_dir / "clean"
    deg_dir = output_dir / "degraded"
    clean_dir.mkdir(parents=True, exist_ok=True)
    deg_dir.mkdir(parents=True, exist_ok=True)

    rows: list[dict[str, str]] = []
    idx = 0
    for src in files:
        dur = _probe_duration(ffprobe, src)
        if dur < seg_sec + 2.0:
            continue
        max_ss = dur - seg_sec - 1.0
        for s_i in range(segs_per_track):
            ss = rng.uniform(1.0, max_ss)
            stem = f"seg_{idx:06d}"
            c_wav = clean_dir / f"{stem}.wav"
            d_wav = deg_dir / f"{stem}.wav"
            subprocess.run(
                [ffmpeg, "-hide_banner", "-nostdin", "-y", "-v", "error",
                 "-ss", f"{ss:.2f}", "-t", f"{seg_sec:.2f}", "-i", str(src),
                 "-map", "0:a:0", "-vn", "-ar", str(sr), "-ac", "2",
                 "-c:a", "pcm_f32le", str(c_wav)],
                check=True, creationflags=_SUBPROCESS_FLAGS,
            )
            _degrade_segment(ffmpeg, c_wav, d_wav, profile, sr, rng)
            split = "val" if rng.random() < val_ratio else "train"
            rows.append({
                "id": stem,
                "split": split,
                "clean": c_wav.relative_to(output_dir).as_posix(),
                "degraded": d_wav.relative_to(output_dir).as_posix(),
                "source": src.name,
                "profile": profile,
            })
            idx += 1

    if not rows:
        raise RuntimeError("Không cắt được đoạn mẫu hợp lệ nào (kiểm tra độ dài file nguồn).")

    manifest = output_dir / "manifest.csv"
    with open(manifest, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=["id", "split", "clean", "degraded", "source", "profile"])
        writer.writeheader()
        writer.writerows(rows)

    n_train = sum(1 for r in rows if r["split"] == "train")
    n_val = len(rows) - n_train
    return n_train, n_val


def main() -> int:
    ap = argparse.ArgumentParser(description="Tạo bộ dữ liệu cặp sạch/nén cho AP-BWE, NovaSR, Apollo.")
    ap.add_argument("--input-dir", required=True, type=Path, help="Thư mục chứa nhạc lossless gốc (FLAC/WAV 48k+)")
    ap.add_argument("--output-dir", required=True, type=Path, help="Thư mục xuất dataset")
    ap.add_argument("--profile", default="mixed", choices=["youtube_v0", "mp3_low", "lowpass_12k", "mixed"])
    ap.add_argument("--sr", type=int, default=48000, help="Sample rate mục tiêu (48000 cho AP-BWE/NovaSR, 44100 cho Apollo)")
    ap.add_argument("--seg-sec", type=float, default=8.0, help="Độ dài mỗi đoạn (giây)")
    ap.add_argument("--segs-per-track", type=int, default=8, help="Số đoạn cắt mỗi bài")
    ap.add_argument("--val-ratio", type=float, default=0.1, help="Tỉ lệ tập validation")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    n_train, n_val = build_dataset(
        args.input_dir,
        args.output_dir,
        profile=args.profile,
        sr=args.sr,
        seg_sec=args.seg_sec,
        segs_per_track=args.segs_per_track,
        val_ratio=args.val_ratio,
        seed=args.seed,
    )
    print(f"Dataset ready at {args.output_dir}: {n_train} train, {n_val} val pairs.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
