"""Shared dataset, multi-resolution STFT loss, and ONNX verification helpers."""

from __future__ import annotations

import csv
import inspect
from pathlib import Path
import random
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset


def _load_wav_tensor(path: Path) -> tuple[torch.Tensor, int]:
    """Load WAV file as float32 tensor [C, T] in [-1, 1] without requiring torchaudio."""
    try:
        import torchaudio

        wav, sr = torchaudio.load(str(path))
        return wav.float(), int(sr)
    except Exception:
        import wave

        with wave.open(str(path), "rb") as wf:
            ch = wf.getnchannels()
            sw = wf.getsampwidth()
            sr = wf.getframerate()
            raw = wf.readframes(wf.getnframes())
        if sw == 2:
            arr = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
        elif sw == 4:
            arr = np.frombuffer(raw, dtype=np.int32).astype(np.float32) / 2147483648.0
        else:
            raise ValueError(f"Unsupported sample width {sw} in {path}")
        arr = arr.reshape(-1, ch).T.copy()
        return torch.from_numpy(arr), int(sr)


class PairedWavDataset(Dataset):
    """Dataset reading paired (degraded, clean) WAV paths from manifest.csv."""

    def __init__(
        self,
        dataset_dir: Path,
        split: str = "train",
        crop_samples: int = 96000,
        mono: bool = False,
        seed: int = 42,
    ) -> None:
        self.dataset_dir = Path(dataset_dir)
        self.split = split
        self.crop_samples = int(crop_samples)
        self.mono = mono
        self.rng = random.Random(seed)
        manifest = self.dataset_dir / "manifest.csv"
        if not manifest.is_file():
            nested = list(self.dataset_dir.glob("*/manifest.csv"))
            if nested:
                manifest = nested[0]
                self.dataset_dir = manifest.parent
            else:
                raise FileNotFoundError(f"Missing manifest.csv in {self.dataset_dir}")

        self.items: list[tuple[Path, Path]] = []
        with open(manifest, "r", encoding="utf-8") as fh:
            for row in csv.DictReader(fh):
                if row.get("split", "train") == split:
                    c_rel = row["clean"].replace("\\", "/")
                    d_rel = row["degraded"].replace("\\", "/")
                    c_path = self.dataset_dir / c_rel
                    d_path = self.dataset_dir / d_rel
                    if c_path.is_file() and d_path.is_file():
                        self.items.append((d_path, c_path))
        if not self.items:
            raise RuntimeError(f"No '{split}' samples found in {manifest}")

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        d_path, c_path = self.items[idx]
        deg, _ = _load_wav_tensor(d_path)
        cln, _ = _load_wav_tensor(c_path)
        n = min(deg.shape[-1], cln.shape[-1])
        deg = deg[:, :n]
        cln = cln[:, :n]

        if self.mono:
            deg = deg.mean(dim=0, keepdim=True)
            cln = cln.mean(dim=0, keepdim=True)
        elif deg.shape[0] == 1:
            deg = deg.repeat(2, 1)
            cln = cln.repeat(2, 1)

        if n > self.crop_samples:
            if self.split == "train":
                st = self.rng.randint(0, n - self.crop_samples)
            else:
                st = (n - self.crop_samples) // 2
            deg = deg[:, st : st + self.crop_samples]
            cln = cln[:, st : st + self.crop_samples]
        elif n < self.crop_samples:
            pad = self.crop_samples - n
            deg = F.pad(deg, (0, pad))
            cln = F.pad(cln, (0, pad))
        return deg, cln


class MultiResolutionSTFTLoss(nn.Module):
    """Multi-resolution spectral convergence + log-magnitude L1 loss."""

    def __init__(
        self,
        fft_sizes: tuple[int, ...] = (512, 1024, 2048),
        hop_sizes: tuple[int, ...] = (128, 256, 512),
        win_lengths: tuple[int, ...] = (512, 1024, 2048),
    ) -> None:
        super().__init__()
        self.fft_sizes = fft_sizes
        self.hop_sizes = hop_sizes
        self.win_lengths = win_lengths
        for i, wl in enumerate(win_lengths):
            self.register_buffer(f"win_{i}", torch.hann_window(wl), persistent=False)

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        if pred.ndim == 3:
            pred = pred.reshape(-1, pred.shape[-1])
            target = target.reshape(-1, target.shape[-1])
        loss = pred.new_zeros(())
        for i, (n_fft, hop, wl) in enumerate(zip(self.fft_sizes, self.hop_sizes, self.win_lengths)):
            win = getattr(self, f"win_{i}").to(pred.device)
            sp_p = torch.stft(pred, n_fft, hop, wl, window=win, return_complex=True)
            sp_t = torch.stft(target, n_fft, hop, wl, window=win, return_complex=True)
            mag_p = torch.sqrt(sp_p.real.square() + sp_p.imag.square() + 1e-7)
            mag_t = torch.sqrt(sp_t.real.square() + sp_t.imag.square() + 1e-7)
            sc = torch.norm(mag_t - mag_p, p="fro") / (torch.norm(mag_t, p="fro") + 1e-7)
            log_l1 = F.l1_loss(torch.log(mag_p + 1e-5), torch.log(mag_t + 1e-5))
            loss = loss + sc + log_l1
        return loss / float(len(self.fft_sizes))


def anti_wrap_phase_loss(pha_pred: torch.Tensor, pha_gt: torch.Tensor) -> torch.Tensor:
    """Anti-wrapping phase L1 loss in [-pi, pi]."""
    diff = pha_pred - pha_gt
    wrapped = torch.atan2(torch.sin(diff), torch.cos(diff))
    return wrapped.abs().mean()


def _build_mel_filterbank(
    sr: int,
    n_fft: int,
    n_mels: int,
    f_min: float = 40.0,
    f_max: float | None = None,
) -> torch.Tensor:
    """Build HTK triangular mel filterbank matrix [n_mels, n_fft // 2 + 1] in pure PyTorch."""
    f_hi = float(f_max) if f_max is not None else float(sr) * 0.5
    hz_to_mel = lambda f: 2595.0 * np.log10(1.0 + f / 700.0)
    mel_to_hz = lambda m: 700.0 * (10.0 ** (m / 2595.0) - 1.0)
    m_pts = np.linspace(hz_to_mel(f_min), hz_to_mel(f_hi), n_mels + 2)
    f_pts = mel_to_hz(m_pts)
    bins = np.floor((n_fft + 1) * f_pts / float(sr)).astype(np.int64)
    n_freqs = n_fft // 2 + 1
    fb = np.zeros((n_mels, n_freqs), dtype=np.float32)
    for m in range(1, n_mels + 1):
        f_l, f_c, f_r = bins[m - 1], bins[m], bins[m + 1]
        if f_c > f_l:
            for k in range(max(0, f_l), min(n_freqs, f_c)):
                fb[m - 1, k] = (k - f_l) / float(f_c - f_l)
        if f_r > f_c:
            for k in range(max(0, f_c), min(n_freqs, f_r)):
                fb[m - 1, k] = (f_r - k) / float(f_r - f_c)
        if 0 <= f_c < n_freqs and fb[m - 1, f_c] == 0.0:
            fb[m - 1, f_c] = 1.0
    # Slight upper-band weighting (1.0 -> 1.6) to preserve high-frequency detail
    band_w = np.linspace(1.0, 1.6, n_mels, dtype=np.float32)[:, None]
    return torch.from_numpy(fb * band_w)


class MelPerceptualLoss(nn.Module):
    """Multi-scale log-Mel perceptual L1 loss with upper-band emphasis (pure PyTorch)."""

    def __init__(
        self,
        sample_rate: int = 48000,
        fft_sizes: tuple[int, ...] = (512, 1024, 2048),
        n_mels: int = 80,
    ) -> None:
        super().__init__()
        self.fft_sizes = fft_sizes
        for i, n_fft in enumerate(fft_sizes):
            self.register_buffer(f"win_{i}", torch.hann_window(n_fft), persistent=False)
            self.register_buffer(f"fb_{i}", _build_mel_filterbank(sample_rate, n_fft, n_mels), persistent=False)

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        if pred.ndim == 3:
            pred = pred.reshape(-1, pred.shape[-1])
            target = target.reshape(-1, target.shape[-1])
        pred_f = pred.float()
        tgt_f = target.float()
        loss = pred_f.new_zeros(())
        for i, n_fft in enumerate(self.fft_sizes):
            hop = n_fft // 4
            win = getattr(self, f"win_{i}").to(pred_f.device)
            fb = getattr(self, f"fb_{i}").to(pred_f.device)
            sp_p = torch.stft(pred_f, n_fft, hop, n_fft, window=win, return_complex=True)
            sp_t = torch.stft(tgt_f, n_fft, hop, n_fft, window=win, return_complex=True)
            mag_p = torch.sqrt(sp_p.real.square() + sp_p.imag.square() + 1e-7)
            mag_t = torch.sqrt(sp_t.real.square() + sp_t.imag.square() + 1e-7)
            mel_p = torch.log(torch.matmul(fb, mag_p) + 1e-5)
            mel_t = torch.log(torch.matmul(fb, mag_t) + 1e-5)
            loss = loss + F.l1_loss(mel_p, mel_t)
        return loss / float(len(self.fft_sizes))


class LightweightSpectralDiscriminator(nn.Module):
    """Compact 4-layer 2D spectral-norm STFT discriminator for crisp HF texture."""

    def __init__(self, n_fft: int = 1024, hop: int = 256, base_ch: int = 32) -> None:
        super().__init__()
        self.n_fft = n_fft
        self.hop = hop
        self.register_buffer("win", torch.hann_window(n_fft), persistent=False)
        sn = nn.utils.spectral_norm
        self.layers = nn.ModuleList([
            sn(nn.Conv2d(1, base_ch, kernel_size=3, stride=(2, 2), padding=1)),
            sn(nn.Conv2d(base_ch, base_ch * 2, kernel_size=3, stride=(2, 2), padding=1)),
            sn(nn.Conv2d(base_ch * 2, base_ch * 4, kernel_size=3, stride=(2, 2), padding=1)),
            sn(nn.Conv2d(base_ch * 4, base_ch * 4, kernel_size=3, stride=(2, 1), padding=1)),
        ])
        self.head = sn(nn.Conv2d(base_ch * 4, 1, kernel_size=3, padding=1))

    def forward(self, wav: torch.Tensor) -> tuple[torch.Tensor, list[torch.Tensor]]:
        if wav.ndim == 3:
            wav = wav.reshape(-1, wav.shape[-1])
        sp = torch.stft(wav.float(), self.n_fft, self.hop, self.n_fft, window=self.win.to(wav.device), return_complex=True)
        h = torch.log(torch.sqrt(sp.real.square() + sp.imag.square() + 1e-7) + 1e-5).unsqueeze(1)
        feats: list[torch.Tensor] = []
        for layer in self.layers:
            h = F.leaky_relu(layer(h), 0.2)
            feats.append(h)
        return self.head(h), feats


def hinge_disc_loss(real_logits: torch.Tensor, fake_logits: torch.Tensor) -> torch.Tensor:
    return F.relu(1.0 - real_logits).mean() + F.relu(1.0 + fake_logits).mean()


def hinge_gen_loss(fake_logits: torch.Tensor) -> torch.Tensor:
    return -fake_logits.mean()


def feature_matching_loss(real_feats: list[torch.Tensor], fake_feats: list[torch.Tensor]) -> torch.Tensor:
    if not real_feats:
        return torch.tensor(0.0)
    return sum(F.l1_loss(ff, rf.detach()) for rf, ff in zip(real_feats, fake_feats)) / float(len(real_feats))


def resolve_amp_dtype(device: torch.device, amp_mode: str = "auto") -> torch.dtype | None:
    """Resolve torch autocast dtype ('auto' -> bf16 if supported else fp16 on CUDA; None on CPU/off)."""
    mode = (amp_mode or "off").lower()
    if mode == "off" or device.type != "cuda":
        return None
    if mode == "bf16":
        return torch.bfloat16
    if mode == "fp16":
        return torch.float16
    if hasattr(torch.cuda, "is_bf16_supported") and torch.cuda.is_bf16_supported():
        return torch.bfloat16
    return torch.float16


def is_cuda_oom(exc: BaseException) -> bool:
    """Return True if exc represents a CUDA out-of-memory error."""
    oom_cls = getattr(torch.cuda, "OutOfMemoryError", None)
    if oom_cls is not None and isinstance(exc, oom_cls):
        return True
    return "out of memory" in str(exc).lower()


def export_onnx_compat(model: nn.Module, args: tuple[Any, ...], out_path: Path, **kwargs: Any) -> None:
    """Export ONNX using TorchScript exporter (dynamo=False on PyTorch 2.6+) to avoid opset-17/18 mismatches."""
    if "dynamo" in inspect.signature(torch.onnx.export).parameters:
        kwargs.setdefault("dynamo", False)
    torch.onnx.export(model, args, str(out_path), **kwargs)


def verify_onnx_io(
    onnx_path: Path,
    feed_dict: dict[str, Any],
    expected_out_shapes: list[tuple[int, ...]] | None = None,
) -> list[np.ndarray]:
    """Verify exported ONNX model with ONNX Runtime CPUExecutionProvider."""
    import onnxruntime as ort

    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    outs = sess.run(None, feed_dict)
    for idx, arr in enumerate(outs):
        if not np.all(np.isfinite(arr)):
            raise RuntimeError(f"ONNX output #{idx} in {onnx_path.name} contains NaN/Inf")
        if expected_out_shapes and tuple(arr.shape) != tuple(expected_out_shapes[idx]):
            raise RuntimeError(
                f"ONNX output #{idx} shape {arr.shape} != expected {expected_out_shapes[idx]}"
            )
    return outs
