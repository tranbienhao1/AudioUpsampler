"""Acoustic near-duplicate finder and best-quality keeper using NumPy spectral/energy signatures."""

from __future__ import annotations

import os
from pathlib import Path
import shutil
import subprocess
from typing import Any

import numpy as np

import audio_metrics

_SUBPROCESS_FLAGS = getattr(subprocess, "CREATE_NO_WINDOW", 0) if os.name == "nt" else 0
_LOSSLESS_CODECS = frozenset({"flac", "pcm_s16le", "pcm_s24le", "pcm_s32le", "pcm_f32le", "alac", "wavpack", "ape"})


def _quality_score(info: dict[str, Any]) -> float:
    codec = str(info.get("codec", "") or "").lower()
    is_lossless = codec in _LOSSLESS_CODECS or codec.startswith("pcm_")
    sr = float(info.get("sample_rate", 0) or 0)
    bits = float(info.get("bits_per_sample", 0) or 0)
    br = float(info.get("bit_rate", 0) or 0)
    return (1000.0 if is_lossless else 0.0) + (sr / 100.0) + (bits * 10.0) + (br / 1000.0)


def compute_acoustic_signature(
    source: Path,
    *,
    max_sec: float = 30.0,
    ffmpeg: str | None = None,
) -> dict[str, Any]:
    """Compute a 128-dim unit-L2 acoustic signature (64 log-freq + 64 temporal energy) + quality score."""
    ffmpeg_exe = ffmpeg or shutil.which("ffmpeg")
    if not ffmpeg_exe:
        raise RuntimeError("Không tìm thấy FFmpeg để phân tích chữ ký âm thanh.")

    src = Path(source).expanduser().resolve()
    info = audio_metrics.inspect_audio(src)
    dur = float(info.get("duration", 0.0) or 0.0)

    cmd = [
        ffmpeg_exe,
        "-hide_banner",
        "-nostdin",
        "-v",
        "error",
        "-t",
        f"{float(max_sec):.1f}",
        "-i",
        str(src),
        "-map",
        "0:a:0",
        "-vn",
        "-ac",
        "1",
        "-ar",
        "8000",
        "-f",
        "f32le",
        "pipe:1",
    ]
    res = subprocess.run(cmd, capture_output=True, creationflags=_SUBPROCESS_FLAGS)
    pcm = np.frombuffer(res.stdout, dtype="<f4") if (res.returncode == 0 and res.stdout) else np.zeros(0, dtype=np.float32)

    if pcm.size < 256:
        vec = np.zeros(128, dtype=np.float32)
    else:
        # 64-bin log-frequency magnitude profile
        n_fft = 2048
        hop = 1024
        if pcm.size < n_fft:
            padded = np.zeros(n_fft, dtype=np.float32)
            padded[: pcm.size] = pcm
            frames = padded[None, :]
        else:
            n_fr = 1 + (pcm.size - n_fft) // hop
            idx = np.arange(n_fft)[None, :] + (np.arange(n_fr)[:, None] * hop)
            frames = pcm[idx]
        win = np.hanning(n_fft).astype(np.float32)
        mag = np.mean(np.abs(np.fft.rfft(frames * win[None, :], axis=1)), axis=0)
        # Map bins 1..1024 into 64 log-spaced bands
        edges = np.unique(np.geomspace(1, mag.size, num=65).astype(np.int32))
        spec_bins = np.zeros(64, dtype=np.float64)
        for bi in range(min(64, max(1, edges.size - 1))):
            lo = int(edges[bi])
            hi = int(edges[bi + 1]) if bi + 1 < edges.size else mag.size
            if hi > lo:
                spec_bins[bi] = float(np.mean(mag[lo:hi]))
        spec_bins = np.log1p(spec_bins)
        s_norm = float(np.linalg.norm(spec_bins))
        if s_norm > 1e-9:
            spec_bins /= s_norm

        # 64-bin temporal energy envelope
        chunks = np.array_split(np.abs(pcm.astype(np.float64)), 64)
        env_bins = np.array([float(np.sqrt(np.mean(c * c))) if c.size else 0.0 for c in chunks], dtype=np.float64)
        e_norm = float(np.linalg.norm(env_bins))
        if e_norm > 1e-9:
            env_bins /= e_norm

        vec_raw = np.concatenate([spec_bins, env_bins]).astype(np.float32)
        v_norm = float(np.linalg.norm(vec_raw))
        vec = (vec_raw / v_norm) if v_norm > 1e-9 else vec_raw

    return {
        "path": src,
        "vec": vec,
        "duration": dur,
        "quality_score": _quality_score(info),
        "codec": str(info.get("codec", "")),
        "sample_rate": int(info.get("sample_rate", 0) or 0),
    }


def find_near_duplicates(
    paths: list[Path],
    *,
    sim_threshold: float = 0.96,
    max_dur_diff_sec: float = 3.0,
) -> list[dict[str, Any]]:
    """Cluster acoustically identical tracks across different codecs/bitrates and pick best quality to keep."""
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise RuntimeError("Không tìm thấy FFmpeg.")

    sigs: list[dict[str, Any]] = []
    for p in paths:
        if Path(p).is_file():
            try:
                sigs.append(compute_acoustic_signature(Path(p), ffmpeg=ffmpeg))
            except Exception:
                continue

    n = len(sigs)
    if n < 2:
        return []

    parent = list(range(n))

    def _find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def _union(a: int, b: int) -> None:
        ra, rb = _find(a), _find(b)
        if ra != rb:
            parent[rb] = ra

    pair_sims: dict[tuple[int, int], float] = {}
    for i in range(n):
        vi = sigs[i]["vec"]
        if float(np.linalg.norm(vi)) < 1e-6:
            continue
        for j in range(i + 1, n):
            if abs(sigs[i]["duration"] - sigs[j]["duration"]) > max_dur_diff_sec:
                continue
            vj = sigs[j]["vec"]
            if float(np.linalg.norm(vj)) < 1e-6:
                continue
            sim = float(np.dot(vi, vj))
            if sim >= sim_threshold:
                _union(i, j)
                pair_sims[(i, j)] = sim

    groups: dict[int, list[int]] = {}
    for i in range(n):
        groups.setdefault(_find(i), []).append(i)

    results: list[dict[str, Any]] = []
    for idxs in groups.values():
        if len(idxs) < 2:
            continue
        ordered = sorted(idxs, key=lambda k: sigs[k]["quality_score"], reverse=True)
        min_sim = min(
            (pair_sims[(min(a, b), max(a, b))] for ai, a in enumerate(idxs) for b in idxs[ai + 1 :] if (min(a, b), max(a, b)) in pair_sims),
            default=sim_threshold,
        )
        results.append({
            "keep": sigs[ordered[0]]["path"],
            "duplicates": [sigs[k]["path"] for k in ordered[1:]],
            "similarity": round(min_sim, 4),
        })
    return results
