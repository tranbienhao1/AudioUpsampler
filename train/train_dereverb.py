"""Train & export DeReverb MDX ONNX matching ai_stem.py (Reverb_HQ_By_FoxJoy.onnx, 44.1 kHz)."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from train_common import PairedWavDataset, export_onnx_compat, verify_onnx_io

_SR = 44100
_NFFT = 6144
_HOP = 1024
_DIM_F = 3072
_DIM_T = 512


class _ConvBlock2D(nn.Module):
    def __init__(self, c_in: int, c_out: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(c_in, c_out, 3, padding=1),
            nn.GroupNorm(min(8, c_out), c_out),
            nn.GELU(),
            nn.Conv2d(c_out, c_out, 3, padding=1),
            nn.GroupNorm(min(8, c_out), c_out),
            nn.GELU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class MDXDeReverbNet(nn.Module):
    """Lightweight 2D U-Net predicting reverb stem [B, 4, 3072, 512]."""

    def __init__(self, base_c: int = 24) -> None:
        super().__init__()
        self.enc1 = _ConvBlock2D(4, base_c)
        self.enc2 = _ConvBlock2D(base_c, base_c * 2)
        self.enc3 = _ConvBlock2D(base_c * 2, base_c * 4)
        self.dec2 = _ConvBlock2D(base_c * 4 + base_c * 2, base_c * 2)
        self.dec1 = _ConvBlock2D(base_c * 2 + base_c, base_c)
        self.out_conv = nn.Conv2d(base_c, 4, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, 4, 3072, 512]
        e1 = self.enc1(x)
        e2 = self.enc2(F.avg_pool2d(e1, kernel_size=4, stride=4))
        e3 = self.enc3(F.avg_pool2d(e2, kernel_size=4, stride=4))
        d2 = F.interpolate(e3, scale_factor=4, mode="bilinear", align_corners=False)
        d2 = self.dec2(torch.cat([d2, e2], dim=1))
        d1 = F.interpolate(d2, scale_factor=4, mode="bilinear", align_corners=False)
        d1 = self.dec1(torch.cat([d1, e1], dim=1))
        return self.out_conv(d1)


def _add_synthetic_reverb(dry_2ch: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Synthesize stereo room reverb tail via FFT convolution; return (wet, reverb_stem)."""
    b, c, n = dry_2ch.shape
    rir_len = int(0.45 * _SR)
    t = torch.linspace(0.0, 1.0, rir_len, device=dry_2ch.device).view(1, 1, rir_len)
    decay = torch.empty((b, 1, 1), device=dry_2ch.device).uniform_(3.5, 9.0)
    wet_gain = torch.empty((b, 1, 1), device=dry_2ch.device).uniform_(0.18, 0.50)
    rir = torch.randn((b, c, rir_len), device=dry_2ch.device) * torch.exp(-decay * t)
    rir[:, :, : int(0.015 * _SR)] = 0.0
    rir = rir / (rir.pow(2).sum(dim=-1, keepdim=True).sqrt().clamp_min(1e-6)) * wet_gain

    fft_len = 1
    while fft_len < n + rir_len:
        fft_len *= 2
    rev_full = torch.fft.irfft(
        torch.fft.rfft(dry_2ch, n=fft_len) * torch.fft.rfft(rir, n=fft_len),
        n=fft_len,
    )
    reverb_tail = rev_full[:, :, :n]
    wet = torch.clamp(dry_2ch + reverb_tail, -1.0, 1.0)
    return wet, wet - dry_2ch


def _stft_mdx(wav_2ch: torch.Tensor, win: torch.Tensor) -> torch.Tensor:
    """Convert [B, 2, N] -> [B, 4, 3072, 512] matching ai_stem.py MDX layout."""
    b, c, n = wav_2ch.shape
    sp = torch.stft(wav_2ch.reshape(b * c, n), _NFFT, _HOP, _NFFT, window=win, center=True, return_complex=True)
    sp = sp[:, :_DIM_F, :_DIM_T]
    if sp.shape[-1] < _DIM_T:
        sp = F.pad(sp, (0, _DIM_T - sp.shape[-1]))
    sp = sp.reshape(b, c, _DIM_F, _DIM_T)
    return torch.stack([sp[:, 0].real, sp[:, 0].imag, sp[:, 1].real, sp[:, 1].imag], dim=1)


def export_onnx(model: nn.Module, out_path: Path, device: torch.device) -> None:
    model.eval()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    dummy = torch.randn(1, 4, _DIM_F, _DIM_T, device=device)
    export_onnx_compat(
        model,
        (dummy,),
        out_path,
        input_names=["input"],
        output_names=["output"],
        dynamic_axes={"input": {0: "batch_size"}, "output": {0: "batch_size"}},
        opset_version=17,
    )
    verify_onnx_io(out_path, {"input": dummy.cpu().numpy()}, [(1, 4, _DIM_F, _DIM_T)])
    print(f"Exported and verified {out_path}")


def main() -> int:
    ap = argparse.ArgumentParser(description="Train DeReverb & export models/Reverb_HQ_By_FoxJoy.onnx")
    ap.add_argument("--dataset-dir", required=True, type=Path, help="Dataset dir (44.1 kHz clean WAVs)")
    ap.add_argument("--save-dir", default=Path("checkpoints/dereverb"), type=Path)
    ap.add_argument("--export-onnx", default=Path("models/Reverb_HQ_By_FoxJoy.onnx"), type=Path)
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch-size", type=int, default=2)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--crop-samples", type=int, default=264600)
    ap.add_argument("--base-c", type=int, default=24)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_ds = PairedWavDataset(args.dataset_dir, split="train", crop_samples=args.crop_samples, mono=False)
    val_ds = PairedWavDataset(args.dataset_dir, split="val", crop_samples=args.crop_samples, mono=False)
    train_dl = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, drop_last=True)
    val_dl = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False)

    model = MDXDeReverbNet(base_c=args.base_c).to(device)
    win = torch.hann_window(_NFFT, device=device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, args.epochs))

    args.save_dir.mkdir(parents=True, exist_ok=True)
    best_val = float("inf")
    for epoch in range(1, args.epochs + 1):
        model.train()
        tr_loss = 0.0
        for _, cln in train_dl:
            dry = cln.to(device)
            wet, rev_tgt = _add_synthetic_reverb(dry)
            sp_in = _stft_mdx(wet, win)
            sp_tgt = _stft_mdx(rev_tgt, win)
            sp_pr = model(sp_in)
            loss = F.l1_loss(sp_pr, sp_tgt)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            tr_loss += float(loss.item())
        sched.step()

        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for _, cln in val_dl:
                dry = cln.to(device)
                wet, rev_tgt = _add_synthetic_reverb(dry)
                sp_in = _stft_mdx(wet, win)
                sp_tgt = _stft_mdx(rev_tgt, win)
                val_loss += float(F.l1_loss(model(sp_in), sp_tgt).item())

        tr_avg = tr_loss / max(1, len(train_dl))
        val_avg = val_loss / max(1, len(val_dl))
        print(f"Epoch {epoch:03d}/{args.epochs:03d} | train={tr_avg:.4f} | val={val_avg:.4f}")
        if val_avg < best_val:
            best_val = val_avg
            torch.save(model.state_dict(), args.save_dir / "best.pt")

    model.load_state_dict(torch.load(args.save_dir / "best.pt", map_location=device))
    export_onnx(model, args.export_onnx, device)
    return 0


if __name__ == "__main__":
    sys.exit(main())
