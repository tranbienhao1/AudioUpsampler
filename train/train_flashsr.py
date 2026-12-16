"""Train & export FlashSR ONNX matching ai_sr.py (16 kHz -> 48 kHz, len = 3*N)."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from train_common import MultiResolutionSTFTLoss, PairedWavDataset, export_onnx_compat, verify_onnx_io


class _Snake1D(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        self.alpha = nn.Parameter(torch.ones(1, channels, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + (1.0 / (self.alpha + 1e-8)) * torch.sin(self.alpha * x).square()


class _ResBlock1D(nn.Module):
    def __init__(self, channels: int, dilation: int = 1) -> None:
        super().__init__()
        self.c1 = nn.Conv1d(channels, channels, 3, padding=dilation, dilation=dilation)
        self.a1 = _Snake1D(channels)
        self.c2 = nn.Conv1d(channels, channels, 3, padding=1)
        self.a2 = _Snake1D(channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.c1(self.a1(x))
        h = self.c2(self.a2(h))
        return x + h


class FlashSRNet(nn.Module):
    """Lightweight 16 kHz -> 48 kHz waveform SR matching models/flashsr.onnx I/O."""

    def __init__(self, channels: int = 64) -> None:
        super().__init__()
        self.in_conv = nn.Conv1d(1, channels, 7, padding=3)
        # stride=3, kernel_size=5, padding=1 -> exact output length 3*N for any N
        self.up = nn.ConvTranspose1d(channels, channels, kernel_size=5, stride=3, padding=1)
        self.blocks = nn.Sequential(
            _ResBlock1D(channels, dilation=1),
            _ResBlock1D(channels, dilation=3),
            _ResBlock1D(channels, dilation=5),
            _ResBlock1D(channels, dilation=7),
        )
        self.out_conv = nn.Conv1d(channels, 1, 7, padding=3)

    def forward(self, audio_values: torch.Tensor) -> torch.Tensor:
        # audio_values: [B, N] -> reconstruction: [B, 3*N]
        x = audio_values.unsqueeze(1)
        base = F.interpolate(x, scale_factor=3.0, mode="linear", align_corners=False)
        h = self.up(F.gelu(self.in_conv(x)))
        h = self.blocks(h)
        out = base + self.out_conv(h)
        return out.squeeze(1)


def _downsample_48k_to_16k(wav_48k: torch.Tensor) -> torch.Tensor:
    return F.interpolate(wav_48k, scale_factor=1.0 / 3.0, mode="linear", align_corners=False).squeeze(1)


def export_onnx(model: nn.Module, out_path: Path, device: torch.device) -> None:
    model.eval()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    n_in = 16000
    dummy = torch.randn(2, n_in, device=device)
    export_onnx_compat(
        model,
        (dummy,),
        out_path,
        input_names=["audio_values"],
        output_names=["reconstruction"],
        dynamic_axes={
            "audio_values": {0: "batch_size", 1: "input_num_samples"},
            "reconstruction": {0: "batch_size", 1: "output_num_samples"},
        },
        opset_version=17,
    )
    verify_onnx_io(
        out_path,
        {"audio_values": dummy.cpu().numpy()},
        [(2, 3 * n_in)],
    )
    print(f"Exported and verified {out_path}")


def main() -> int:
    ap = argparse.ArgumentParser(description="Train FlashSR & export models/flashsr.onnx")
    ap.add_argument("--dataset-dir", required=True, type=Path)
    ap.add_argument("--save-dir", default=Path("checkpoints/flashsr"), type=Path)
    ap.add_argument("--export-onnx", default=Path("models/flashsr.onnx"), type=Path)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--crop-samples", type=int, default=96000)
    ap.add_argument("--channels", type=int, default=64)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_ds = PairedWavDataset(args.dataset_dir, split="train", crop_samples=args.crop_samples, mono=True)
    val_ds = PairedWavDataset(args.dataset_dir, split="val", crop_samples=args.crop_samples, mono=True)
    train_dl = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, drop_last=True)
    val_dl = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False)

    model = FlashSRNet(channels=args.channels).to(device)
    mr_stft = MultiResolutionSTFTLoss().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, args.epochs))

    args.save_dir.mkdir(parents=True, exist_ok=True)
    best_val = float("inf")
    for epoch in range(1, args.epochs + 1):
        model.train()
        tr_loss = 0.0
        for deg, cln in train_dl:
            deg_16 = _downsample_48k_to_16k(deg.to(device))
            cln_48 = cln.squeeze(1).to(device)
            pred_48 = model(deg_16)
            tgt = cln_48[:, : pred_48.shape[-1]]
            loss = 2.0 * F.l1_loss(pred_48, tgt) + mr_stft(pred_48, tgt)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            tr_loss += float(loss.item())
        sched.step()

        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for deg, cln in val_dl:
                deg_16 = _downsample_48k_to_16k(deg.to(device))
                cln_48 = cln.squeeze(1).to(device)
                pred_48 = model(deg_16)
                tgt = cln_48[:, : pred_48.shape[-1]]
                val_loss += float((2.0 * F.l1_loss(pred_48, tgt) + mr_stft(pred_48, tgt)).item())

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
